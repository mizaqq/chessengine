"""Small population-based training (change pbt-small; Jaderberg et al. 2017, arXiv 1711.09846).

A population of `--members` learners trains in rounds. Each round, every member trains `--segment-updates` updates
(`scripts.run_experiment` from its latest checkpoint, Adam state resumed) with its own settings. In the PBT arm it then
plays a fitness match against a fixed reference (`scripts.eval_matrix`). Exploit is truncation selection: the lowest
scorer copies the highest scorer's checkpoint and settings when the gap is at least `--min-gap` (a noise guard).
Explore perturbs each copied setting by 0.8 or 1.2. The control arm (`--control`) runs the same starting settings and
segments with no fitness match until the last round and no exploit/explore (the paper's random-search baseline).

Usage:
  python -m scripts.pbt --out experiments/pbt/PBT --start experiments/anchoring/R0 \
      --reference experiments/anchoring/R0L --prior experiments/human-pretraining/slhi4_256 [--control] \
      [--set key=value ...]
"""
import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

# Evolved settings and their log-uniform starting ranges (about 2x either side of the defaults).
RANGES = {"learning_rate": (5e-5, 2e-4), "entropy_coef": (0.003, 0.03), "mmd_alpha": (0.01, 0.2)}


def initial_settings(n, seed):
    """n members' starting settings, log-uniform in RANGES, reproducible from `seed`."""
    rng = random.Random(seed)
    return [{k: math.exp(rng.uniform(math.log(lo), math.log(hi))) for k, (lo, hi) in RANGES.items()} for _ in range(n)]


def exploit(scores, min_gap):
    """Truncation selection for a small population: (loser, winner) if the lowest score is at least `min_gap` below
    the highest, else None. Ties go to the lowest index."""
    lo = min(range(len(scores)), key=lambda i: (scores[i], i))
    hi = max(range(len(scores)), key=lambda i: (scores[i], -i))
    if scores[hi] - scores[lo] >= min_gap:
        return lo, hi
    return None


def explore(settings, rng):
    """Each setting independently times 0.8 or 1.2."""
    return {k: v * rng.choice((0.8, 1.2)) for k, v in settings.items()}


def _run(cmd):
    print("$", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-2000:], res.stderr[-4000:], file=sys.stderr)
        raise RuntimeError(f"command failed ({res.returncode})")
    return res


def train_segment(out, init_from, settings, args):
    sets = [f"init_from={init_from}", f"opponent_prior={args.prior}", f"max_updates={args.segment_updates}",
            f"learning_rate={settings['learning_rate']}", f"min_lr={settings['learning_rate']}",
            f"entropy_coef={settings['entropy_coef']}", f"mmd_alpha={settings['mmd_alpha']}", *args.set]
    _run([sys.executable, "-m", "scripts.run_experiment", "--out", str(out), "--set", *sets])


def fitness(member_dir, args, seed, out_file):
    _run([sys.executable, "-m", "scripts.eval_matrix", f"REF={args.reference}", f"M={member_dir}",
          "--games", str(args.games), "--seed", str(seed), "--workers", "1", "--out", str(out_file)])
    return json.load(open(out_file))["table"]["M"]["REF"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--segment-updates", type=int, default=50)
    ap.add_argument("--games", type=int, default=100, help="fitness games per colour")
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="recipe overrides passed to every segment")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "pbt_log.json"
    log = json.load(open(log_path)) if log_path.exists() else {
        "arm": "control" if args.control else "pbt", "args": {k: str(v) for k, v in vars(args).items()},
        "members": [{"dir": args.start, "settings": s} for s in initial_settings(args.members, args.seed)],
        "rounds": []}
    members = log["members"]

    for r in range(len(log["rounds"]), args.rounds):
        entry = {"round": r + 1, "members": []}
        for i, m in enumerate(members):
            out = args.out / f"m{i}" / f"r{r + 1:02d}"
            train_segment(out, m["dir"], m["settings"], args)
            m["dir"] = str(out)
        last = r + 1 == args.rounds
        scores = None
        if not args.control or last:
            scores = [fitness(m["dir"], args, args.seed * 1000 + (r + 1) * 10 + i, Path(m["dir"]) / "fitness.json")
                      for i, m in enumerate(members)]
        entry["members"] = [{"dir": m["dir"], "settings": dict(m["settings"]),
                             "score": None if scores is None else scores[i]} for i, m in enumerate(members)]
        if not args.control and not last:
            pick = exploit(scores, args.min_gap)
            entry["copies"] = []
            if pick is not None:
                lo, hi = pick
                rng = random.Random(args.seed * 1000 + r + 1)      # per round, so a resumed run draws the same
                members[lo] = {"dir": members[hi]["dir"], "settings": explore(members[hi]["settings"], rng)}
                entry["copies"].append({"loser": lo, "winner": hi, "gap": scores[hi] - scores[lo],
                                        "new_settings": members[lo]["settings"]})
        log["rounds"].append(entry)
        log["members"] = members
        json.dump(log, open(log_path, "w"), indent=1)
        print(f"round {r + 1}: scores {None if scores is None else [round(s, 3) for s in scores]} "
              f"copies {entry.get('copies')}", flush=True)


if __name__ == "__main__":
    main()
