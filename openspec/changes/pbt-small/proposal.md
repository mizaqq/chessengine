## Why

The batch size and the MMD magnet both changed where training stalls, and they interacted: MMD helped at 64 boards
and not at 128. Settings have so far been tuned by hand, one 3-16 h run at a time. Population-based training (Jaderberg
et al. 2017) tunes them *during* training: weak learners copy strong ones and perturb their settings.

The owner chose PBT as the third new technique (2026-10-19: "a"), in a small honest version with the recommended
settings. Claude stated beforehand that it is borderline for our compute, for two reasons:
- the paper reports that populations of 10 or fewer suffer "higher variance and … poorer results", and we can afford 4;
- the fitness has to be a noisy strength measure, about ±0.05 per match.

## What Changes

- **A PBT orchestrator, `scripts/pbt.py`.** No change to training code.
  - 4 members, each a 16-board run from R0, trained in 12 segments of 50 updates (600 in total). Each segment is
    `scripts.run_experiment` from the member's last checkpoint, with its Adam state resumed.
  - **Fitness:** after each segment, a 200-game match against a fixed reference, R0L.
  - **Exploit (truncation selection, the paper's §4.1.1 (b)):** the member with the lowest score copies the weights,
    optimizer and settings of the one with the highest, but only if the gap is at least 0.05 (our noise guard). With 4
    members, "bottom 20% / top 20%" is one member each.
  - **Explore (perturb):** each copied setting is multiplied by 0.8 or 1.2, independently.
  - **Evolved settings:** `learning_rate` (start log-uniform in [5e-5, 2e-4]), `entropy_coef` ([0.003, 0.03]) and
    `mmd_alpha` ([0.01, 0.2]). The seed is fixed, so the starting sets are reproducible.
  - A log `pbt_log.json` records per round each member's settings, score and copy events.
- **Control (random search, the paper's own baseline):** the same 4 starting settings, the same 12 segments, no exploit
  or explore. Because both arms restart in segments, they share the segment artefacts: the opponent-pool snapshots and
  the magnet reset every 50 updates.
- **Final evaluation:** each arm's best member by its last fitness score gets ladders at seeds 0 and 1 and 400 games
  against the other arm's best.

## Capabilities

### New Capabilities
- `population-training`: a small PBT loop (segments, fitness match, truncation exploit with a noise guard, perturb
  explore) over existing training runs.

### Modified Capabilities
<!-- none -->

## Alternatives considered

- **Skip PBT** (the owner's other option). Jaderberg et al. 2017 (https://arxiv.org/abs/1711.09846, §5) find "a population
  size of between 20 and 40 is sufficient", and smaller ones get stuck. That is a reasonable reason to skip it; the owner
  chose to try it for the hands-on learning.
- **The t-test exploit (§4.1.1 (a)):** copy if a random other member is better by Welch's t-test. Our 0.05 gap guard is
  a simpler version of the same idea, avoiding copies on noise.
- **The ladder as fitness:** it is the outside measure, but at about 20 min per member per round it is too slow, and it
  is still ±30 per reading.
- **League training** (AlphaStar, Vinyals et al. 2019, https://doi.org/10.1038/s41586-019-1724-z): a population where
  members are also each other's opponents. That is a bigger change, and it is closer to the opponent-pool and exploiter
  work, which was null.

## How we will know it worked

- **Strength:** PBT's best vs the control's best on two ladders and 400 games. "Worked" means a ladder gap above 30 at
  both seeds, or ≥ 0.54 head to head.
- **What the population discovered:** the settings' trajectories over the 12 rounds. Does the learning rate fall, as
  the paper's populations "discovered" learning-rate decay? Does `mmd_alpha` drift up or down? How many copies happened?
- **Noise:** how often the bottom and top members swap between rounds. Frequent swaps mean the fitness is mostly noise.

Owner's prediction: _not asked (optional)._ Claude's expectation:
- level with the control;
- two to four copies over 12 rounds;
- learning-rate drift too small to read.

## What to understand

- Exploit and explore: copying a better member is what drives the gains in the paper ("majority of the performance boost
  comes from copying solutions"), and perturbing is what keeps searching.
- Why a population is a schedule search: copied settings evolve over time, so PBT finds schedules, not single values.
- Why a noisy fitness and a tiny population make PBT greedy on noise, and what the gap guard does about it.
- **Outside chess:** tuning recommendation or bidding models online with several variants in production. Weak variants
  are replaced by perturbed copies of strong ones. It is the same exploit/explore loop, and it has the same danger of
  chasing noise in a short A/B window.

## Impact

- New `scripts/pbt.py` (orchestration only) and tests in `tests/scripts/test_pbt.py` for the selection and perturbation
  logic.
- New driver `experiments/pbt/run.sh` (`PBT`, `CONTROL`, `FINAL`).
- No changes to `src/`.
