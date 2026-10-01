"""Where do the gifts sit in the policy? (move-consequence probe, 2026-09-29)

The attack probe (scripts/probe_attacks.py) showed the trunk reads current hanging pieces at
AUC 0.99, so the gifts are not a failure to see what is hanging now. This asks what the
policy does with moves that *create* a gift. The network plays Stockfish exactly as in the
gift audit (sampled moves, as the ladder plays). At every network ply every legal move is
labelled with the audit's own rule (scripts/blunder_audit.classify: allows mate in one, or
lets the opponent win >= 3 net material it could not win before), and the full policy is
recorded, together with a second model's policy on the same positions (default: the SL
prior).

Reported per model:
  gift mass          probability the policy puts on gift moves (positions where a gift and a
                     safe move both exist), against the uniform share of gift moves
  expected / 100     100 * mean gift mass over all plies = gifts per 100 plies if sampled
  greedy / 100       gifts per 100 plies if the argmax were played on the same positions
  played gifts       the gifts actually played: their probability, and how often they were the
                     argmax (a preferred move) versus a low-probability draw (a sampling slip)

    python -m scripts.probe_gift_moves --ckpt experiments/width/CONTROL600 \
        --compare experiments/human-pretraining/slhi2_256 --games 30

Value-drop part (same day): does the value head charge a gift on the spot? The learner's V is
recorded at each of its plies; for every lambda in LAMBDAS the advantage each move would get
(terminal-only reward, as in the recipe: shaping none) is recomputed over the learner's own plies,
A_t = delta_t + gamma * lambda * A_(t+1), delta_t = gamma * V(next own ply) - V(s_t), with the game
result in place of V at the end. Reported: mean advantage of gift vs safe moves, the effect size
(difference / pooled std), and the share of gift moves that get a positive advantage. `--opponent
prior` replaces Stockfish with the sampled SL prior, a lenient opponent like the training pool.
"""
import argparse
import json
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from scripts.blunder_audit import classify, punished
from scripts.eval_elo import FLOOR, CEIL
from src.envs.open_spiel_env import OpenSpielEnv
from src.model.checkpoints import load_models
from src.model.orientation import orient_black

WHITE, BLACK = 1, 0
GAMMA = 0.99
LAMBDAS = (1.0, 0.95, 0.9, 0.8, 0.0)


@torch.no_grad()
def policy(model, env, player):
    obs = torch.tensor(env.state(), dtype=torch.float32).unsqueeze(0)
    if player == BLACK:
        obs = orient_black(obs)
    mask = env.get_legal_actions().unsqueeze(0)
    probs, value = model(obs, mask)
    return probs.squeeze(0), float(value.reshape(-1)[0])


def advantages(values, result, lam):
    """GAE over the learner's own plies with only a terminal reward (result from its side)."""
    adv, nxt = [0.0] * len(values), result
    a = 0.0
    for t in reversed(range(len(values))):
        delta = GAMMA * nxt - values[t] if t < len(values) - 1 else result - values[t]
        a = delta + (GAMMA * lam * a if t < len(values) - 1 else 0.0)
        adv[t] = a
        nxt = values[t]
    return adv


def play(model, other, engine, network_is_white, movetime, threshold, max_plies=300):
    """One game; one record per network ply. engine None: the `other` model is the opponent."""
    env = OpenSpielEnv()
    env.reset(max_plies=max_plies)
    board = chess.Board()
    rows = []
    while not env.is_done():
        player = env.get_current_player()
        if (player == WHITE) == network_is_white:
            fen = board.fen()
            (p, v), (q, _) = policy(model, env, player), policy(other, env, player)
            legal = env.get_legal_actions().nonzero().flatten().tolist()
            kinds = {}
            for a in legal:
                g = classify(fen, env.env.get_state.action_to_string(player, a), threshold)
                kinds[a] = "mate" if g["mate"] else "material" if g["material"] else None
            action = int(torch.multinomial(p, 1))
            gift = [a for a in legal if kinds[a]]
            rows.append({
                "n_legal": len(legal), "n_gift": len(gift),
                "mass": float(p[gift].sum()) if gift else 0.0,
                "mass_other": float(q[gift].sum()) if gift else 0.0,
                "argmax_gift": kinds[int(p.argmax())] is not None,
                "argmax_gift_other": kinds[int(q.argmax())] is not None,
                "played": kinds[action], "p_played": float(p[action]),
                "rank_played": int((p > p[action]).sum()),
                "value": v, "fen": fen, "punished": False,
            })
            san = env.env.get_state.action_to_string(player, action)
            rows[-1]["san"] = san
            board.push_san(san)
        else:
            if engine is None:
                action = int(torch.multinomial(policy(other, env, player)[0], 1))
                reply = env.env.get_state.action_to_string(player, action)
                move = board.parse_san(reply)
            else:
                move = engine.play(board, chess.engine.Limit(time=movetime)).move
                reply = board.san(move)
                action = next(iter(env.actions_for_uci([move.uci()])))
            if rows and rows[-1]["played"] and "reply" not in rows[-1]:
                g = {"mate": rows[-1]["played"] == "mate", "material": rows[-1]["played"] == "material"}
                rows[-1]["punished"] = any(punished(rows[-1]["fen"], rows[-1]["san"], reply, g, threshold).values())
            if rows:
                rows[-1]["reply"] = reply
            board.push(move)
        env.step([action])
    res = env.game_result() or "draw"
    result = 0.0 if res == "draw" else (1.0 if (res == "white_win") == network_is_white else -1.0)
    values = [r["value"] for r in rows]
    for lam in LAMBDAS:
        for r, a in zip(rows, advantages(values, result, lam)):
            r[f"adv_{lam}"] = a
    for t, r in enumerate(rows):
        r["result"] = result
        r["t"], r["n"] = t, len(rows)
        for k in ("fen", "san", "reply"):
            r.pop(k, None)
    return rows


def summarise(rows):
    r = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    both = (r["n_gift"] > 0) & (r["n_gift"] < r["n_legal"])       # a gift and a safe move exist
    played = np.array([x is not None for x in r["played"]])
    pp = r["p_played"][played]
    out = {
        "plies": len(rows),
        "positions_with_gift_option": float(both.mean()),
        "uniform_gift_share": float((r["n_gift"][both] / r["n_legal"][both]).mean()),
        "gift_mass": float(r["mass"][both].mean()),
        "gift_mass_other": float(r["mass_other"][both].mean()),
        "expected_per100": 100 * float(r["mass"].mean()),
        "expected_per100_other": 100 * float(r["mass_other"].mean()),
        "greedy_per100": 100 * float(r["argmax_gift"].mean()),
        "greedy_per100_other": 100 * float(r["argmax_gift_other"].mean()),
        "played_per100": 100 * float(played.mean()),
        "played_mate_per100": 100 * float(np.mean([x == "mate" for x in r["played"]])),
        "played_gifts": int(played.sum()),
        "played_gift_was_argmax": float((r["rank_played"][played] == 0).mean()) if played.any() else None,
        "played_gift_p_median": float(np.median(pp)) if played.any() else None,
        "played_gift_p_below_0.1": float((pp < 0.1).mean()) if played.any() else None,
        "played_gift_p_above_0.5": float((pp > 0.5).mean()) if played.any() else None,
        "played_gift_punished": float(r["punished"][played].mean()) if played.any() else None,
        "learner_score": float((r["result"].mean() + 1) / 2),
    }
    for lam in LAMBDAS:
        a = r[f"adv_{lam}"]
        g, safe = a[played], a[~played]
        pooled = np.sqrt((g.var() + safe.var()) / 2) + 1e-9
        out[f"lambda_{lam}"] = {"gift_mean": float(g.mean()), "safe_mean": float(safe.mean()),
                                "effect_size": float((g.mean() - safe.mean()) / pooled),
                                "gift_positive_share": float((g > 0).mean()),
                                "safe_positive_share": float((safe > 0).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--compare", default="experiments/human-pretraining/slhi2_256")
    ap.add_argument("--elo", type=int, default=1320)
    ap.add_argument("--games", type=int, default=30, help="games per colour")
    ap.add_argument("--movetime", type=float, default=0.02)
    ap.add_argument("--threshold", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opponent", choices=("stockfish", "prior"), default="stockfish")
    ap.add_argument("--dump", default=None, help="write every learner ply (value, gift kind, punished, result) as JSON")
    ap.add_argument("--out", default="experiments/probe-attacks/gift_moves.json")
    args = ap.parse_args()
    model, _, _, _ = load_models(args.ckpt)
    other, _, _, _ = load_models(args.compare)
    model.eval(); other.eval()
    torch.manual_seed(args.seed)
    rows = []
    def run(engine):
        for g in range(args.games):
            for white in (True, False):
                rows.extend(play(model, other, engine, white, args.movetime, args.threshold))
            print(f"game pair {g + 1}/{args.games}: {len(rows)} plies", flush=True)
    if args.opponent == "prior":
        run(None)
    else:
        with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": int(max(FLOOR, min(CEIL, args.elo)))})
            run(engine)
    if args.dump:
        keep = ("value", "played", "punished", "result", "t", "n", "p_played")
        Path(args.dump).write_text(json.dumps([{k: r[k] for k in keep} for r in rows]))
    s = summarise(rows)
    for k, v in s.items():
        if isinstance(v, dict):
            print(f"  {k:32s} " + "  ".join(f"{kk} {vv:+.3f}" for kk, vv in v.items()))
        else:
            print(f"  {k:32s} {v:.3f}" if isinstance(v, float) else f"  {k:32s} {v}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, "compare": args.compare, "opponent": args.opponent, "elo": args.elo,
                                          "games_per_colour": args.games, "summary": s}, indent=2))


if __name__ == "__main__":
    main()
