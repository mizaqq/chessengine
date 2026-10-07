"""Does an IQL critic know a mistake? (change iql-pretraining)

On held-out whole-game rows (with `fen` and `uci`): V's explained variance against the game result, and the mean
advantage Q(s, a) - V(s) of human moves that the gift rule (`blunder_audit.classify`: mate in one allowed, or >= 3
net material) flags, against all other moves.

Usage: python -m scripts.iql_diagnose --critic experiments/offline-rl/C7 [--eval data/games/human_whole_eval.npz]
         [--limit 20000] [--out experiments/offline-rl/diag_C7.json]
"""
import argparse
import json
from pathlib import Path

import chess
import numpy as np
import torch

from scripts.blunder_audit import classify
from scripts.iql_critic import critic_qv
from scripts.prepare_games import unpack_obs
from scripts.pretrain_human import explained_variance
from src.model.checkpoints import load_models


def gift_flags(fens, ucis):
    out = []
    for fen, uci in zip(fens, ucis):
        board = chess.Board(str(fen))
        g = classify(str(fen), board.san(chess.Move.from_uci(str(uci))))
        out.append(g["mate"] or g["material"])
    return np.array(out, dtype=bool)


@torch.no_grad()
def diagnose(critic, data, idx, batch=512):
    advs, vs = [], []
    for start in range(0, len(idx), batch):
        rows = idx[start:start + batch]
        obs = unpack_obs(data["obs"][rows], data["nop"][rows])
        q_all, v = critic_qv(critic, obs)
        action = torch.tensor(data["action"][rows].astype(np.int64))
        advs.append(q_all.gather(1, action[:, None]).squeeze(1) - v); vs.append(v)
    adv, v = torch.cat(advs).numpy(), torch.cat(vs)
    gift = gift_flags(data["fen"][idx], data["uci"][idx])
    z = torch.tensor(data["z"][idx])
    res = {"n": int(len(idx)), "v_explained_variance": explained_variance(z, v),
           "gift_count": int(gift.sum()), "safe_count": int((~gift).sum()),
           "gift_adv_mean": float(adv[gift].mean()) if gift.any() else None,
           "safe_adv_mean": float(adv[~gift].mean()) if (~gift).any() else None}
    res["gift_minus_safe"] = (res["gift_adv_mean"] - res["safe_adv_mean"]
                              if res["gift_adv_mean"] is not None and res["safe_adv_mean"] is not None else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--critic", type=Path, required=True)
    ap.add_argument("--eval", default="data/games/human_whole_eval.npz")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    d = np.load(args.eval)
    data = {k: d[k] for k in ("obs", "nop", "action", "z", "fen", "uci")}
    n = len(data["action"])
    idx = np.sort(np.random.default_rng(args.seed).choice(n, size=min(args.limit, n), replace=False))
    critic = load_models(args.critic)[0].eval()
    res = {"critic": str(args.critic)} | diagnose(critic, data, idx)
    print(json.dumps(res, indent=1))
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
