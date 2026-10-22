"""Supervised pretraining on human moves (AlphaGo's first stage, Silver et al. 2016).

Loss per position: -log p(human move) + value_weight * (v - z)^2, where p is the
masked softmax the network already produces and z is the game outcome from the
mover's side. The value weight is small (0.01, the value AlphaGo Zero used for its
supervised comparison) so the value head does not overfit outcomes shared by all
positions of a game; PPO re-fits it later.

Offline RL (change awr-pretraining, 2026-10-05; Peng et al. 2019, advantage-weighted regression):
with --awr-beta the move loss is weighted per position by w = min(exp((z - V(s)) / beta), max_weight),
normalised to mean 1 over the batch (a deviation from the paper so every arm takes the same mean step;
V is the network's own value, no gradient through the weight). --value-only trains the value head alone
on a detached trunk with the network in eval mode, so the policy (and its BatchNorm statistics) is
untouched. --init-from fine-tunes an existing checkpoint instead of a fresh network.

IQL policy extraction (change iql-pretraining; Kostrikov et al. 2021, eq 7): with --iql-critic the advantage is
Q(s, a) - V(s) from a frozen critic (scripts/iql_critic.py) and the weight is min(exp(beta adv), max_weight),
normalised the same way (beta = --iql-beta, an inverse temperature).

Usage: python -m scripts.pretrain_human --out experiments/human-pretraining/sl
         [--train data/games/human_train.npz] [--eval data/games/human_eval.npz]
         [--epochs 3] [--batch 256] [--lr 1e-3] [--value-weight 0.01] [--eval-every 200]
         [--max-batches N]   (smoke runs)
         [--init-from DIR] [--value-only] [--awr-beta B] [--awr-max-weight 20]
         [--iql-critic DIR --iql-beta 3 --iql-max-weight 100]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_games import unpack_mask, unpack_obs
from src.model.chess_model import ChessPolicyProbs
from src.model.checkpoints import save_model


def load(path):
    d = np.load(path)
    return {k: d[k] for k in ("obs", "nop", "mask", "action", "z")}


def shard_rows(path):
    """Row count of a prepared .npz without loading the big arrays."""
    with np.load(path) as d:
        return int(d["action"].shape[0])


def epoch_batches(shard_sizes, batch, rng):
    """One epoch over several shards (change groupnorm-prior): yields (shard, row indices). Shards come in a random
    order (none drawn for a single shard, so one-file runs keep their old order), each shard's rows in a random order,
    and a shard's last partial batch is kept. Every row of every shard appears exactly once."""
    order = rng.permutation(len(shard_sizes)) if len(shard_sizes) > 1 else [0]
    for sh in order:
        perm = rng.permutation(shard_sizes[sh])
        for start in range(0, shard_sizes[sh], batch):
            yield int(sh), perm[start:start + batch]


def cosine_lr(step, total, lr, min_lr):
    """min_lr + (lr - min_lr) * (1 + cos(pi * step / total)) / 2 (Loshchilov & Hutter 2017, without restarts)."""
    return min_lr + (lr - min_lr) * (1 + math.cos(math.pi * min(step, total) / total)) / 2


def batch_tensors(data, idx):
    obs = unpack_obs(data["obs"][idx], data["nop"][idx])
    mask = unpack_mask(data["mask"][idx])
    action = torch.tensor(data["action"][idx].astype(np.int64))
    z = torch.tensor(data["z"][idx])
    return obs, mask, action, z


def awr_weights(z, value, beta, max_weight=20.0):
    """Advantage weights for the move loss: raw = exp((z - V) / beta), clipped at max_weight, then
    divided by their batch mean. Returns (weights, stats) with the mean raw weight, the clipped
    fraction and the effective sample fraction (sum w)^2 / (N sum w^2) (1.0 = all positions count
    equally)."""
    with torch.no_grad():
        raw = torch.exp((z - value) / beta)
        clipped = torch.clamp(raw, max=max_weight)
        w = clipped / clipped.mean()
        stats = {"awr_raw_weight": raw.mean().item(),
                 "awr_clip_fraction": (raw > max_weight).float().mean().item(),
                 "awr_effective_fraction": (w.sum().pow(2) / (len(w) * w.pow(2).sum())).item()}
    return w, stats


def critic_advantage(critic, obs, action):
    """Q(s, a) - V(s) of the move played, from a frozen IQL critic (no gradient)."""
    from scripts.iql_critic import critic_qv
    with torch.no_grad():
        q_all, v = critic_qv(critic, obs)
        return q_all.gather(1, action[:, None]).squeeze(1) - v


def loss_terms(model, obs, mask, action, z, value_weight, awr_beta=None, awr_max_weight=20.0, value_only=False,
               critic=None, iql_beta=3.0, iql_max_weight=100.0):
    """Returns (loss, ce, mse, top1, stats). ce is the unweighted move cross-entropy in every mode, so
    behaviour cloning and AWR runs report the same quantity."""
    probs, value = model(obs, mask, detach_value=value_only)
    value = value.squeeze(-1)
    logp = torch.log(probs.gather(1, action[:, None]).squeeze(1) + 1e-8)
    ce = -logp.mean()
    mse = (value - z).pow(2).mean()
    top1 = (probs.argmax(dim=1) == action).float().mean()
    stats = {}
    if value_only:
        return mse, ce, mse, top1, stats
    if critic is not None:                     # exp(beta adv) == exp((adv - 0) / (1 / beta))
        adv = critic_advantage(critic, obs, action)
        w, stats = awr_weights(adv, torch.zeros_like(adv), 1.0 / iql_beta, iql_max_weight)
        move_loss = -(w * logp).mean()
    elif awr_beta is not None:
        w, stats = awr_weights(z, value.detach(), awr_beta, awr_max_weight)
        move_loss = -(w * logp).mean()
    else:
        move_loss = ce
    return move_loss + value_weight * mse, ce, mse, top1, stats


def explained_variance(z, value):
    """1 - Var(z - V) / Var(z): 1 = V predicts every result, 0 = no better than a constant."""
    var_z = z.var(unbiased=False).item()
    return 1.0 - (z - value).var(unbiased=False).item() / var_z if var_z > 0 else 0.0


@torch.no_grad()
def evaluate(model, data, batch=512, limit=None):
    was_training = model.training
    model.eval()
    n = len(data["action"]) if limit is None else min(limit, len(data["action"]))
    ce_sum = hits = 0.0
    zs, vs = [], []
    for start in range(0, n, batch):
        idx = np.arange(start, min(start + batch, n))
        obs, mask, action, z = batch_tensors(data, idx)
        probs, value = model(obs, mask)
        logp = torch.log(probs.gather(1, action[:, None]).squeeze(1) + 1e-8)
        ce_sum += -logp.sum().item(); hits += (probs.argmax(dim=1) == action).float().sum().item()
        zs.append(z); vs.append(value.squeeze(-1))
    model.train(was_training)
    z, v = torch.cat(zs), torch.cat(vs)
    return {"eval_ce": ce_sum / n, "eval_value_mse": (z - v).pow(2).mean().item(), "eval_top1": hits / n, "eval_n": n,
            "eval_value_explained_variance": explained_variance(z, v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["data/games/human_train.npz"],
                    help="one or more prepared .npz files; several are trained shard by shard, one in memory at a time")
    ap.add_argument("--eval", default="data/games/human_eval.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--min-lr", type=float, default=1e-5, help="end of the cosine schedule")
    ap.add_argument("--norm", choices=("batch", "group"), default="batch", help="normalisation of a fresh network")
    ap.add_argument("--value-weight", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-limit", type=int, default=None, help="held-out positions per interim eval")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-filters", type=int, default=128)
    ap.add_argument("--num-blocks", type=int, default=10)
    ap.add_argument("--device", default="auto", help="auto | cpu | mps (see src/model/device.py)")
    ap.add_argument("--init-from", type=Path, default=None, help="checkpoint dir to fine-tune (shape read from it)")
    ap.add_argument("--value-only", action="store_true", help="train the value head alone; the policy is untouched")
    ap.add_argument("--awr-beta", type=float, default=None, help="AWR temperature; unset = behaviour cloning")
    ap.add_argument("--awr-max-weight", type=float, default=20.0, help="AWR weight clip (Peng et al. 2019: 20)")
    ap.add_argument("--iql-critic", type=Path, default=None, help="frozen IQL critic dir (scripts/iql_critic.py)")
    ap.add_argument("--iql-beta", type=float, default=3.0, help="IQL inverse temperature (Kostrikov et al. 2021: 3)")
    ap.add_argument("--iql-max-weight", type=float, default=100.0, help="IQL weight clip (paper: 100)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    ev = load(args.eval)
    sizes = [shard_rows(p) for p in args.train]
    n = sum(sizes)
    total_steps = args.epochs * sum(math.ceil(k / args.batch) for k in sizes)
    if args.max_batches:
        total_steps = min(total_steps, args.max_batches)
    print(f"train {n} positions in {len(sizes)} shard(s), eval {len(ev['action'])}, {total_steps} steps", flush=True)
    from src.model.device import resolve_device
    device = resolve_device(args.device)
    print("device", device, flush=True)
    if args.init_from is not None:
        from src.model.checkpoints import load_models
        model = load_models(args.init_from)[0]
        print("init from", args.init_from, flush=True)
    else:
        model = ChessPolicyProbs(num_filters=args.num_filters, num_blocks=args.num_blocks, norm=args.norm)
    model = model.to(device)
    critic = None
    if args.iql_critic is not None:
        from src.model.checkpoints import load_models as _load
        critic = _load(args.iql_critic)[0].to(device).eval()
        for p in critic.parameters():
            p.requires_grad_(False)
        print("iql critic", args.iql_critic, flush=True)
    # Value-only: eval mode keeps every BatchNorm's running statistics fixed, so the policy is bit-identical.
    model.eval() if args.value_only else model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    log, step, t0 = [], 0, time.time()
    loaded, train = None, None
    for epoch in range(args.epochs):
        for shard, idx in epoch_batches(sizes, args.batch, rng):
            if shard != loaded:
                train = None                          # free the previous shard before loading the next
                train, loaded = load(args.train[shard]), shard
            if args.lr_schedule == "cosine":
                for group in opt.param_groups:
                    group["lr"] = cosine_lr(step, total_steps, args.lr, args.min_lr)
            obs, mask, action, z = batch_tensors(train, idx)
            loss, ce, mse, top1, stats = loss_terms(model, obs, mask, action, z, args.value_weight,
                                                   awr_beta=args.awr_beta, awr_max_weight=args.awr_max_weight,
                                                   value_only=args.value_only, critic=critic,
                                                   iql_beta=args.iql_beta, iql_max_weight=args.iql_max_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % args.eval_every == 0 or step == 1:
                entry = {"step": step, "epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_ce": ce.item(), "train_top1": top1.item(),
                         "train_value_mse": mse.item(), **stats, "elapsed_s": time.time() - t0,
                         **evaluate(model, ev, limit=args.eval_limit)}
                log.append(entry)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()}), flush=True)
                (args.out / "pretrain_log.json").write_text(json.dumps(log, indent=1))
            if args.max_batches and step >= args.max_batches:
                break
        if args.max_batches and step >= args.max_batches:
            break
    final = evaluate(model, ev)
    print("final held-out:", json.dumps(final), flush=True)
    path = save_model(model.eval(), args.out, updates=step)
    (args.out / "pretrain_log.json").write_text(json.dumps(log + [{"step": step, "final": final}], indent=1))
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.out / "run.json").write_text(json.dumps({"config": config, "final": final,
                                                     "steps": step, "elapsed_s": time.time() - t0, "checkpoint": str(path)}, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
