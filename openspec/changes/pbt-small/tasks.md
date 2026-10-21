## 1. Orchestrator

- [x] 1.1 `scripts/pbt.py`: functions `exploit(scores, min_gap)` → (loser, winner) or None; `explore(settings, rng)`;
  `initial_settings(n, seed)`; and the round loop (segments by `run_experiment`, fitness by `eval_matrix` vs the
  reference) with `--control` (no exploit/explore) and `pbt_log.json`. Verify with tests: the spec's copy and no-copy
  scenarios, the perturbation factors, and reproducible starting settings.
- [x] 1.2 A dry run with `--segment-updates 2 --rounds 2 --games 4` at 16 boards on the GPU. Verify the directories, the
  log, and that a copy carries the weights (a forced copy with `--min-gap -1`). Done 2026-10-20: member 1 copied member
  2 in round 1, its round-2 segment started from `m2/r01`, and its settings were member 2's × (0.8, 0.8, 1.2).

## 2. Experiment

- [x] 2.1 `experiments/pbt/run.sh` with `PBT`, `CONTROL` and `FINAL`. Run PBT then CONTROL under `caffeinate -i` with
  the sandbox off.
- [x] 2.2 `FINAL`: ladders (seeds 0 and 1) for each arm's best, and 400 games between them.
- [x] 2.3 Write `experiments/pbt/outcome.md`: strength, the settings' trajectories, copy and swap counts, and the
  verdict.

## 3. Comprehension check with owner

- [ ] 3.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*): with scores (0.42, 0.55, 0.48, 0.50) and
  `min_gap` 0.05, who copies whom, and the possible values of a copied lr of 1e-4 after two perturbation rounds (0.64e-4, 0.96e-4 or 1.44e-4).
  Then *Explain back*: why a population of 4 with a ±0.05 fitness makes PBT greedy on noise. Record demonstrated
  understanding in `learning/records/`.
