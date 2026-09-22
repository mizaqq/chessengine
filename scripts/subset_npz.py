"""Random row subset of a prepared-positions .npz (all keys), for rehearsal during RL without
loading 5.7M positions into memory alongside training.

    python -m scripts.subset_npz data/games/human_hi2_train.npz data/games/human_hi2_rehearse.npz --n 400000
"""
import argparse
import numpy as np
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path); ap.add_argument("dst", type=Path)
ap.add_argument("--n", type=int, default=400_000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
d = np.load(a.src)
n_total = d["action"].shape[0]
idx = np.sort(np.random.RandomState(a.seed).choice(n_total, min(a.n, n_total), replace=False))
np.savez_compressed(a.dst, **{k: d[k][idx] for k in d.files})
print(f"wrote {a.dst}: {len(idx)} of {n_total} rows")
