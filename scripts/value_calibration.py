"""Value calibration check (change value-learning, 2026-09-30): does V predict the actual return, and does
a gift change the result? Reads a `scripts.probe_gift_moves --dump` file (one row per learner ply).

  overall   mean V vs the mean lambda-1 target (gamma^(plies left) x terminal reward) and their correlation
  after     V at the next own ply after a gift / after a safe move, against the actual return there
  matched   plies binned by V before the move (quintiles): the final score after a gift vs after a safe
            move — the causal cost of a gift against this opponent, controlling for how good the position was

    python -m scripts.value_calibration experiments/probe-attacks/calibration_PLAIN2_prior_rows.json
"""
import argparse
import json

import numpy as np

REWARD = {1.0: 2.0, -1.0: -2.0, 0.0: -0.5}     # recipe terminal_rewards: win / loss / draw
GAMMA = 0.99


def analyse(rows, gamma=GAMMA, reward=REWARD):
    v = np.array([r["value"] for r in rows]); t = np.array([r["t"] for r in rows]); n = np.array([r["n"] for r in rows])
    res = np.array([r["result"] for r in rows]); gift = np.array([r["played"] is not None for r in rows])
    G = np.array([gamma ** (r["n"] - r["t"]) * reward[r["result"]] for r in rows])
    has_next = t < n - 1
    v_next = np.where(has_next, np.roll(v, -1), np.nan)
    G_next = np.where(has_next, np.roll(G, -1), np.nan)
    score = (res + 1) / 2
    out = {"plies": len(rows), "gifts": int(gift.sum()), "learner_score": float(score.mean()),
           "mean_v": float(v.mean()), "mean_return": float(G.mean()), "corr": float(np.corrcoef(v, G)[0, 1])}
    for name, m in (("gift", gift & has_next), ("safe", ~gift & has_next)):
        out[name] = {"n": int(m.sum()), "v_before": float(v[m].mean()), "v_after": float(v_next[m].mean()),
                     "drop": float(np.mean(v_next[m] - v[m])), "return_after": float(G_next[m].mean()),
                     "v_after_minus_return": float(np.mean(v_next[m] - G_next[m])), "final_score": float(score[m].mean())}
    bins = np.quantile(v, [0, .2, .4, .6, .8, 1.0])
    out["matched"] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = (v >= lo) & (v <= hi) & has_next
        gm, sm = b & gift, b & ~gift
        if gm.sum() < 10:
            continue
        out["matched"].append({"lo": float(lo), "hi": float(hi), "gift_n": int(gm.sum()), "gift_score": float(score[gm].mean()),
                               "gift_gap": float(np.mean(v_next[gm] - G_next[gm])), "safe_n": int(sm.sum()),
                               "safe_score": float(score[sm].mean()), "safe_gap": float(np.mean(v_next[sm] - G_next[sm]))})
    return out


def report(a) -> str:
    lines = [f"plies {a['plies']}, gifts {a['gifts']}, learner score {a['learner_score']:.3f}",
             f"overall calibration: mean V {a['mean_v']:+.3f} vs mean return {a['mean_return']:+.3f}  (corr {a['corr']:.2f})"]
    for key, name in (("gift", "after a gift"), ("safe", "after a safe move")):
        x = a[key]
        lines.append(f"{name:18s} n {x['n']:5d}  V before {x['v_before']:+.3f}  V after {x['v_after']:+.3f}  drop {x['drop']:+.3f}"
                     f"  | actual return after {x['return_after']:+.3f}  (V after - actual {x['v_after_minus_return']:+.3f})"
                     f"  final score {x['final_score']:.3f}")
    lines += ["", "matched on V before the move (bins), final score and V-after minus actual return:"]
    for b in a["matched"]:
        lines.append(f"  V in [{b['lo']:+.2f}, {b['hi']:+.2f}]  gift n {b['gift_n']:4d} score {b['gift_score']:.3f} (V_after-G {b['gift_gap']:+.3f})"
                     f"   safe n {b['safe_n']:5d} score {b['safe_score']:.3f} (V_after-G {b['safe_gap']:+.3f})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", default=None, help="also write the analysis as JSON")
    args = ap.parse_args()
    a = analyse(json.load(open(args.dump)))
    print(report(a))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(a, f, indent=2)


if __name__ == "__main__":
    main()
