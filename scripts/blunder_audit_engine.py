"""Gift audit against Stockfish (step zero of the reward/opponent decision, 2026-09-23).

Plays the network against Stockfish at one UCI_Elo and applies the one-ply rules
checks of scripts/blunder_audit.py to every network ply: how often does the network
hang mate or >= 3 material, how often does the engine cash it in, and what share of
the lost games contain a punished gift (= losses that trace to a one-move blunder).
No search anywhere on the network's side; the engine is the evaluation opponent only.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import chess
import chess.engine
import torch

from scripts.blunder_audit import classify, punished
from scripts.eval_elo import FLOOR, CEIL, network_action
from src.envs.open_spiel_env import OpenSpielEnv
from src.model.checkpoints import load_models

WHITE, BLACK = 1, 0


def play_and_audit(model, oriented, engine, network_is_white, movetime, threshold, max_plies=300):
    env = OpenSpielEnv()
    env.reset(max_plies=max_plies)
    board = chess.Board()
    moves = []                      # (who, fen_before, san) for every ply
    c = Counter()
    while not env.is_done():
        player = env.get_current_player()
        fen = board.fen()
        if (player == WHITE) == network_is_white:
            action = network_action(model, env, oriented, False)
            san = env.env.get_state.action_to_string(player, action)
            board.push_san(san)
            moves.append(("net", fen, san))
        else:
            result = engine.play(board, chess.engine.Limit(time=movetime))
            san = board.san(result.move)
            board.push(result.move)
            ids = env.actions_for_uci([result.move.uci()])
            if not ids:
                raise RuntimeError(f"engine move {result.move.uci()} not in OpenSpiel actions at {board.fen()}")
            action = next(iter(ids))
            moves.append(("eng", fen, san))
        env.step([action])
    plies = [(fen, san, moves[i + 1][2] if i + 1 < len(moves) else None) for i, (who, fen, san) in enumerate(moves) if who == "net"]
    eng_plies = [(fen, san, moves[i + 1][2] if i + 1 < len(moves) else None) for i, (who, fen, san) in enumerate(moves) if who == "eng"]
    res = env.game_result() or "draw"
    if res == "draw":
        outcome = "draw"
    else:
        won_white = res == "white_win"
        outcome = "win" if won_white == network_is_white else "loss"
    first_punished = None
    for i, (fen, san, reply) in enumerate(plies):
        c["plies"] += 1
        gift = classify(fen, san, threshold)
        pun = punished(fen, san, reply, gift, threshold)
        for kind in ("mate", "material"):
            if gift[kind]:
                c[f"gift_{kind}"] += 1
                if pun[kind]:
                    c[f"punished_{kind}"] += 1
                    if first_punished is None:
                        first_punished = (i, kind)
    for fen, san, reply in eng_plies:
        gift = classify(fen, san, threshold)
        pun = punished(fen, san, reply, gift, threshold)
        for kind in ("mate", "material"):
            if gift[kind]:
                c[f"eng_gift_{kind}"] += 1
                c[f"net_punished_{kind}"] += int(pun[kind])
    c["eng_plies"] = len(eng_plies)
    return outcome, c, first_punished, len(plies)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="NAME=ckpt_dir")
    ap.add_argument("--elo", type=int, default=1320)
    ap.add_argument("--games", type=int, default=20, help="games per colour")
    ap.add_argument("--movetime", type=float, default=0.02)
    ap.add_argument("--threshold", type=int, default=3)
    ap.add_argument("--engine", default="stockfish")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    report = {"elo": args.elo, "games_per_colour": args.games, "movetime": args.movetime, "seed": args.seed, "ckpts": {}}
    with chess.engine.SimpleEngine.popen_uci(args.engine) as engine:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": int(max(FLOOR, min(CEIL, args.elo)))})
        for spec in args.ckpts:
            name, path = spec.split("=", 1)
            model, _, oriented, _ = load_models(path)
            model.eval()
            torch.manual_seed(args.seed)
            tot = Counter(); outcomes = Counter(); lost_with_gift = 0; first_gift_ply = []; game_len = []
            for g in range(args.games):
                for white in (True, False):
                    outcome, c, first, n = play_and_audit(model, oriented, engine, white, args.movetime, args.threshold)
                    tot += c; outcomes[outcome] += 1; game_len.append(n)
                    if outcome == "loss":
                        if first is not None:
                            lost_with_gift += 1; first_gift_ply.append(first[0])
            r = {"outcomes": dict(outcomes), "network_plies": tot["plies"], "mean_game_plies": sum(game_len) / len(game_len)}
            for kind in ("mate", "material"):
                n, p = tot[f"gift_{kind}"], tot[f"punished_{kind}"]
                r[f"gift_{kind}_per100"] = 100 * n / tot["plies"] if tot["plies"] else None
                r[f"gift_{kind}"] = n
                r[f"punish_rate_{kind}"] = p / n if n else None
            for kind in ("mate", "material"):
                n, p = tot[f"eng_gift_{kind}"], tot[f"net_punished_{kind}"]
                r[f"engine_gift_{kind}_per100"] = 100 * n / tot["eng_plies"] if tot["eng_plies"] else None
                r[f"engine_gift_{kind}"] = n
                r[f"network_punish_rate_{kind}"] = p / n if n else None
            r["losses"] = outcomes["loss"]
            r["losses_with_punished_gift"] = lost_with_gift
            r["share_losses_with_punished_gift"] = lost_with_gift / outcomes["loss"] if outcomes["loss"] else None
            r["median_ply_of_first_punished_gift"] = sorted(first_gift_ply)[len(first_gift_ply) // 2] if first_gift_ply else None
            report["ckpts"][name] = r
            print(f"{name:16s} {dict(outcomes)}  plies {tot['plies']}  mate gifts/100 {r['gift_mate_per100']:.2f} punished {r['punish_rate_mate']}"
                  f"  material gifts/100 {r['gift_material_per100']:.2f} punished {r['punish_rate_material']}"
                  f"  losses with punished gift {lost_with_gift}/{outcomes['loss']}  first at ply {r['median_ply_of_first_punished_gift']}\n"
                  f"{'':16s} engine: mate gifts/100 {r['engine_gift_mate_per100']:.2f} net punished {r['network_punish_rate_mate']}"
                  f"  material gifts/100 {r['engine_gift_material_per100']:.2f} net punished {r['network_punish_rate_material']}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
