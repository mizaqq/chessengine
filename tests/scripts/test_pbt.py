"""Small PBT (change pbt-small): the spec scenarios for exploit, explore and reproducible starts."""
import random

from scripts.pbt import RANGES, exploit, explore, initial_settings


def test_copy():
    assert exploit([0.42, 0.55, 0.48, 0.50], 0.05) == (0, 1)


def test_gap_too_small():
    assert exploit([0.48, 0.52, 0.50, 0.49], 0.05) is None


def test_ties_go_to_lowest_index():
    assert exploit([0.4, 0.6, 0.4, 0.6], 0.05) == (0, 1)


def test_perturbation_factors():
    copied = {"learning_rate": 1e-4, "entropy_coef": 0.01, "mmd_alpha": 0.05}
    rng = random.Random(0)
    for _ in range(50):
        new = explore(copied, rng)
        for k, v in new.items():
            assert min(abs(v / copied[k] - 0.8), abs(v / copied[k] - 1.2)) < 1e-9


def test_reproducible_start_in_range():
    a, b = initial_settings(4, 7), initial_settings(4, 7)
    assert a == b and len(a) == 4 and a != initial_settings(4, 8)
    for s in a:
        for k, (lo, hi) in RANGES.items():
            assert lo <= s[k] <= hi
