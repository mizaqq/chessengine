"""Linear probe: does the trunk already see attacked and hanging pieces? (2026-09-29)

Before adding an auxiliary attack head (KataGo's per-square ownership target, Wu 2019 §4),
check whether the information is already in the features the heads read. A frozen
network's trunk output [C, 8, 8] is fed square by square to one linear layer (a 1x1
conv, C -> 1) trained to predict a rules-computed label at that square. High probe
quality = the trunk encodes it, the gifts are a decision problem; low = a perception
problem an auxiliary target could teach.

Targets, in the mover's oriented frame (labels from python-chess, no engine):
  A_opp  the opponent attacks this square                      (all squares)
  B      my piece here is attacked and not defended             (my non-king pieces)
  C      the opponent wins >= 1 material capturing it (one exchange,
         the gift audit's capture_gain; no search)               (my non-king pieces)
  C3     the same with >= 3, the audit's gift threshold          (my non-king pieces)
  C_not_B  C on the pieces B calls safe (defended but still losing, e.g. a knight
           attacked by a pawn and defended by the queen)         (reported, not trained)

Controls: the same probe on the raw 20 input planes at the square (the floor: one
square's contents cannot say what attacks it) and on a randomly initialised network of
the same shape (how much a linear probe gets from untrained conv features).

    python -m scripts.probe_attacks --ckpt experiments/width/CONTROL600 \
        --ckpt experiments/human-pretraining/slhi2_256 --positions 25000
"""
import argparse
import csv
import json
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

from src.envs.open_spiel_env import OpenSpielEnv, capture_gain
from src.model.checkpoints import load_models
from src.model.chess_model import ChessPolicyProbs
from src.model.orientation import orient_black

TARGETS = ("A_opp", "B", "C", "C3")


def labels(board: chess.Board):
    """Per-square labels [5, 8, 8] (A_opp, B, C, C3, my_piece) in the mover's frame."""
    me, opp = board.turn, not board.turn
    out = np.zeros((5, 8, 8), dtype=np.float32)
    null = board.copy(stack=False)
    null.push(chess.Move.null())                   # opponent to move, for its captures
    for sq in chess.SQUARES:
        r, f = chess.square_rank(sq), chess.square_file(sq)
        row = r if me == chess.WHITE else 7 - r
        out[0, row, f] = board.is_attacked_by(opp, sq)
        piece = board.piece_at(sq)
        if piece is None or piece.color != me or piece.piece_type == chess.KING:
            continue
        out[4, row, f] = 1
        attacked = board.is_attacked_by(opp, sq)
        out[1, row, f] = attacked and not board.is_attacked_by(me, sq)
        if attacked:
            gain = max((capture_gain(null, m) for m in null.legal_moves if m.to_square == sq), default=0)
            out[2, row, f] = gain >= 1
            out[3, row, f] = gain >= 3
    return out


def build(fens):
    env = OpenSpielEnv()
    obs, lab = [], []
    for fen in fens:
        board = chess.Board(fen)
        if board.is_check():                       # a null move from check is not a position
            continue
        env.reset(fen=fen)
        o = torch.tensor(env.state(), dtype=torch.float32)
        if board.turn == chess.BLACK:
            o = orient_black(o)
        obs.append(o)
        lab.append(torch.from_numpy(labels(board)))
    return torch.stack(obs), torch.stack(lab)


@torch.no_grad()
def trunk(model, obs, device, batch=512):
    model = model.to(device).eval()
    out = []
    for i in range(0, len(obs), batch):
        x = model.res_tower(model.conv_input(obs[i:i + batch].to(device)))
        out.append(x.half().cpu())
    return torch.cat(out)


def auc(score, y):
    """Area under the ROC curve (rank form; ties count half)."""
    order = torch.argsort(score)
    ranks = torch.empty_like(score)
    ranks[order] = torch.arange(1, len(score) + 1, dtype=score.dtype)
    pos = y.bool()
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_probe(feat_tr, y_tr, m_tr, feat_te, y_te, m_te, device, epochs=30, lr=1e-2):
    """Per-square logistic regression on the rows where the mask is set; returns test metrics."""
    Xtr = feat_tr.permute(0, 2, 3, 1)[m_tr.bool()].float()          # [n, C]
    ytr = y_tr[m_tr.bool()]
    Xte = feat_te.permute(0, 2, 3, 1)[m_te.bool()].float()
    yte = y_te[m_te.bool()]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = ((Xtr - mu) / sd).to(device), ((Xte - mu) / sd).to(device)
    ytr = ytr.to(device)
    w = torch.zeros(Xtr.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    pos_weight = ((1 - ytr.mean()) / ytr.mean().clamp_min(1e-6)).detach()   # balance rare labels
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xtr), device=device).split(8192):
            loss = F.binary_cross_entropy_with_logits(Xtr[idx] @ w + b, ytr[idx], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        s = (Xte @ w + b).cpu()
    pred = s > 0
    yb = yte.bool()
    tp = int((pred & yb).sum())
    prec = tp / max(int(pred.sum()), 1)
    rec = tp / max(int(yb.sum()), 1)
    return {"auc": auc(s, yte), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-9), "base_rate": float(yte.mean()),
            "n_test": int(len(yte))}, s, yte


def probe_all(name, feat_tr, lab_tr, feat_te, lab_te, device):
    res = {}
    for t, tgt in enumerate(TARGETS):
        mask_tr = torch.ones_like(lab_tr[:, 0]) if tgt == "A_opp" else lab_tr[:, 4]
        mask_te = torch.ones_like(lab_te[:, 0]) if tgt == "A_opp" else lab_te[:, 4]
        res[tgt], s, _ = fit_probe(feat_tr, lab_tr[:, t], mask_tr, feat_te, lab_te[:, t], mask_te, device)
        if tgt == "C":
            # the owner's case: pieces B calls safe (defended) that still lose an exchange
            b_te = lab_te[:, 1][mask_te.bool()]
            c_te = lab_te[:, 2][mask_te.bool()]
            safe = b_te == 0
            res["C_not_B"] = {"auc_within_defended": auc(s[safe], c_te[safe]),
                              "recall": float(((s[safe] > 0) & (c_te[safe] == 1)).sum() / max(int(c_te[safe].sum()), 1)),
                              "n_positive": int(c_te[safe].sum())}
    print(f"\n{name}")
    for tgt, r in res.items():
        print(f"  {tgt:8s} " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="checkpoint dir (repeatable)")
    ap.add_argument("--fens", default="data/games/midgame_starts_hi06.csv")
    ap.add_argument("--positions", type=int, default=25000)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default="experiments/probe-attacks/result.json")
    args = ap.parse_args()
    torch.manual_seed(0)

    with open(args.fens) as f:
        fens = [row["fen"] for row in csv.DictReader(f)][: args.positions]
    obs, lab = build(fens)
    n_te = int(len(obs) * args.test_frac)
    perm = torch.randperm(len(obs))
    te, tr = perm[:n_te], perm[n_te:]
    print(f"{len(obs)} positions ({len(tr)} train / {len(te)} test), device {args.device}")
    summary = {"positions": len(obs), "fens": args.fens, "results": {}}

    summary["results"]["input_planes"] = probe_all("input planes (floor)", obs[tr].half(), lab[tr], obs[te].half(), lab[te], args.device)
    first = None
    for ckpt in args.ckpt:
        model, _, _, _ = load_models(ckpt)
        first = first or model
        feat = trunk(model, obs, args.device)
        summary["results"][ckpt] = probe_all(ckpt, feat[tr], lab[tr], feat[te], lab[te], args.device)
        del feat
    arch = {"num_filters": first.conv_input[0].weight.shape[0], "num_blocks": len(first.res_tower)}
    feat = trunk(ChessPolicyProbs(**arch), obs, args.device)
    summary["results"]["random_init"] = probe_all(f"random init {arch}", feat[tr], lab[tr], feat[te], lab[te], args.device)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
