"""Implicit Q-Learning critic on whole human games (change iql-pretraining; Kostrikov et al. 2021).

The critic is a `ChessPolicyProbs` loaded from a checkpoint (VFIT) whose policy head's last layer is zeroed and
read as Q(s, .) (raw outputs, one per move); the value head is V(s). Only moves humans played are evaluated:

  Q loss  (eq 6):  (r + gamma (1 - last) (-V(s')) - Q(s, a))^2      s' is the opponent's view, hence the minus
  V loss  (eq 5):  |tau - 1(u < 0)| u^2,   u = Q_target(s, a) - V(s)
  target critic:   Polyak averaging with alpha after every step

r is the game result from the mover's side on a game's last ply and 0 otherwise. Rows whose next row is not the
same game at ply + 1 (a dropped move) and that are not last are left out. The two losses are summed in one step on
the shared critic trunk (the paper alternates separate Q and V networks). The critic runs in eval mode: BatchNorm
keeps VFIT's statistics, so the online and target critics normalise identically.

Usage: python -m scripts.iql_critic --init-from experiments/offline-rl/VFIT --out experiments/offline-rl/C7
         --train data/games/human_whole_train.npz --tau 0.7 [--epochs 1] [--batch 256] [--lr 3e-4]
         [--gamma 0.99] [--alpha 0.005] [--max-steps N] [--device auto]
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_games import has_successor, unpack_obs
from src.model.checkpoints import load_models, save_model


def make_critic(init_from):
    """Load a checkpoint and zero the policy head's last layer, so every Q(s, a) starts at 0."""
    model = load_models(init_from)[0]
    last = model.policy_head[-1]
    torch.nn.init.zeros_(last.weight); torch.nn.init.zeros_(last.bias)
    return model.eval()


def critic_qv(model, obs):
    """(Q(s, .) [B, 4674], V(s) [B]) on the caller's device; ChessPolicyProbs.forward is not used because it
    returns the masked softmax, not raw outputs."""
    dev = model.conv_input[0].weight.device
    x = model.res_tower(model.conv_input(obs.to(dev)))
    return model.policy_head(x).to(obs.device), model.value_head(x).squeeze(-1).to(obs.device)


def td_target(r, last, v_next, gamma):
    """Two-player one-step target: r on a last ply, else r + gamma * (-V(s')). v_next carries no gradient."""
    return r + gamma * (1.0 - last.float()) * (-v_next)


def expectile_loss(u, tau):
    """|tau - 1(u < 0)| u^2, averaged."""
    weight = torch.where(u < 0, 1.0 - tau, tau)
    return (weight * u.pow(2)).mean()


@torch.no_grad()
def polyak(target, online, alpha):
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(1.0 - alpha).add_(po, alpha=alpha)


def critic_losses(online, target, obs, action, r, last, next_obs, tau, gamma):
    """Returns (q_loss, v_loss, stats). next_obs rows for terminal positions are ignored."""
    q_all, v = critic_qv(online, obs)
    q = q_all.gather(1, action[:, None]).squeeze(1)
    with torch.no_grad():
        _, v_next = critic_qv(online, next_obs)
        q_t = critic_qv(target, obs)[0].gather(1, action[:, None]).squeeze(1)
    y = td_target(r, last, v_next, gamma)
    q_loss = (y - q).pow(2).mean()
    v_loss = expectile_loss(q_t - v, tau)
    stats = {"mean_q": q.mean().item(), "mean_v": v.mean().item(), "mean_adv": (q_t - v).mean().item()}
    return q_loss, v_loss, stats


def load_transitions(path, rows=None):
    """`rows` keeps only the first N rows (whole games stay in order; the cut game's final kept row has no
    successor and is not last, so it drops out of the usable set)."""
    d = np.load(path)
    data = {k: d[k][:rows] if rows else d[k] for k in ("obs", "nop", "action", "z", "game", "ply", "last")}
    succ = has_successor(data["game"], data["ply"], data["last"])
    data["succ"] = succ
    data["rows"] = np.flatnonzero(succ | data["last"])        # rows with a usable target
    return data


def batch(data, idx):
    nxt = np.where(data["succ"][idx], idx + 1, idx)          # terminal rows: dummy s' (masked by `last`)
    obs = unpack_obs(data["obs"][idx], data["nop"][idx])
    next_obs = unpack_obs(data["obs"][nxt], data["nop"][nxt])
    action = torch.tensor(data["action"][idx].astype(np.int64))
    last = torch.tensor(data["last"][idx])
    r = torch.where(last, torch.tensor(data["z"][idx]), torch.zeros(len(idx)))
    return obs, action, r, last, next_obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", default="data/games/human_whole_train.npz")
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--alpha", type=float, default=0.005)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=None, help="use only the first N rows (more passes on less data)")
    ap.add_argument("--epoch-checkpoints", action="store_true", help="save the target critic after every epoch")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    from src.model.device import resolve_device
    device = resolve_device(args.device)
    data = load_transitions(args.train, args.rows)
    rows = data["rows"]
    print(f"device {device}; {len(data['action'])} positions, {len(rows)} usable "
          f"({int(data['last'][rows].sum())} terminal)", flush=True)
    online = make_critic(args.init_from).to(device)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    log, step, t0 = [], 0, time.time()
    for epoch in range(args.epochs):
        if args.epoch_checkpoints and epoch > 0:
            save_model(target.eval(), args.out / f"epoch_{epoch}", updates=step)
        order = rows[rng.permutation(len(rows))]
        for start in range(0, len(order), args.batch):
            obs, action, r, last, next_obs = batch(data, order[start:start + args.batch])
            q_loss, v_loss, stats = critic_losses(online, target, obs, action, r, last, next_obs, args.tau, args.gamma)
            opt.zero_grad(); (q_loss + v_loss).backward(); opt.step()
            polyak(target, online, args.alpha)
            step += 1
            if step % args.log_every == 0 or step == 1:
                entry = {"step": step, "q_loss": q_loss.item(), "v_loss": v_loss.item(), **stats,
                         "elapsed_s": time.time() - t0}
                log.append(entry)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()}), flush=True)
                (args.out / "critic_log.json").write_text(json.dumps(log, indent=1))
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break
    path = save_model(target.eval(), args.out, updates=step)          # the target critic is what policies read
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.out / "run.json").write_text(json.dumps({"config": config, "steps": step, "elapsed_s": time.time() - t0,
                                                   "checkpoint": str(path)}, indent=1))
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
