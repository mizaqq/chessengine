"""Shard-wise pretraining and the cosine schedule (change groupnorm-prior): the spec scenarios."""
import json
import math
import sys

import numpy as np

from scripts import pretrain_human
from scripts.pretrain_human import cosine_lr, epoch_batches


def test_every_row_once_in_five_batches():
    batches = list(epoch_batches([5, 3], 2, np.random.default_rng(0)))
    assert len(batches) == 5
    seen = [(sh, int(i)) for sh, idx in batches for i in idx]
    assert sorted(seen) == [(0, i) for i in range(5)] + [(1, i) for i in range(3)]


def test_single_shard_draws_no_shard_order():
    a = [idx.tolist() for _, idx in epoch_batches([7], 3, np.random.default_rng(4))]
    perm = np.random.default_rng(4).permutation(7)
    assert a == [perm[0:3].tolist(), perm[3:6].tolist(), perm[6:].tolist()]


def test_schedule_values():
    assert abs(cosine_lr(0, 100, 1e-3, 1e-5) - 1e-3) < 1e-12
    assert abs(cosine_lr(50, 100, 1e-3, 1e-5) - 5.05e-4) < 1e-12
    assert abs(cosine_lr(100, 100, 1e-3, 1e-5) - 1e-5) < 1e-12


def _shard(path, n, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, 585), np.uint8); mask[:, 0] = 0b11111111          # moves 0-7 legal
    np.savez(path, obs=rng.integers(0, 256, (n, 160), dtype=np.uint8), nop=np.zeros(n, np.float32), mask=mask,
             action=rng.integers(0, 8, n).astype(np.int16), z=rng.choice([-1.0, 0.0, 1.0], n).astype(np.float32),
             mover=np.ones(n, np.int8))


def test_two_shards_group_norm_cosine_end_to_end(tmp_path, monkeypatch):
    a, b, ev = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "ev.npz"
    _shard(a, 5, 1); _shard(b, 3, 2); _shard(ev, 4, 3)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["pretrain_human", "--train", str(a), str(b), "--eval", str(ev), "--out", str(out),
                                      "--epochs", "2", "--batch", "2", "--eval-every", "1", "--num-filters", "8",
                                      "--num-blocks", "1", "--device", "cpu", "--norm", "group",
                                      "--lr-schedule", "cosine", "--lr", "1e-3", "--min-lr", "1e-5"])
    pretrain_human.main()
    run = json.loads((out / "run.json").read_text())
    assert run["steps"] == 10                                    # (3 + 2 batches) x 2 epochs
    lrs = [e["lr"] for e in json.loads((out / "pretrain_log.json").read_text()) if "lr" in e]
    assert abs(lrs[0] - 1e-3) < 1e-12 and all(x >= y for x, y in zip(lrs, lrs[1:]))
    assert abs(lrs[-1] - cosine_lr(9, 10, 1e-3, 1e-5)) < 1e-12
    from src.model.checkpoints import load_models
    assert load_models(out)[0].norm == "group"
