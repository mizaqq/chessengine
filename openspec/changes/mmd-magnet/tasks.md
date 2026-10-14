## 1. Magnet

- [x] 1.1 `update_model(magnet_model=None, magnet_coef=0.0)`: add `magnet_coef × prior_kl_to(..., magnet_model, ...)` to
  each minibatch's loss and return `magnet_kl`. Verify with tests: the spec's two-move row gives KL 0.193 and added loss
  0.0096; the magnet equal to the learner gives 0; coef 0 leaves the update bit-identical.
- [x] 1.2 `run_chess_training(mmd=None)`: the magnet copy at the start, the Polyak step after each update, and
  `magnet_kl` in the logs. Verify with tests: the spec's parameter step (1.0 → 1.02 at rate 0.02), and the magnet
  getting no gradient.
- [x] 1.3 `mmd_alpha` and `mmd_magnet_rate` in `train.py` and `train_default.yaml` (off by default, commented,
  validated, shared network only). Verify with a config test, an integration smoke and the full suite.

## 2. Experiment

- [x] 2.1 `experiments/mmd/run.sh` with `SMOKE [alpha]`, `MMD64` and `EXPLOIT <name> <dir>`. Run `SMOKE` (15 updates from
  B64 at α 0.05), and read entropy, KL stops and `magnet_kl` against the coef-0 smoke (entropy 0.150 → 0.144, no KL
  stops). Halve α once if needed.
  Done 2026-10-13. At α 0.05 over 15 updates: entropy 0.150 → 0.142 (control 0.150 → 0.144), no KL stops, grad norm
  about 0.4, `magnet_kl` 0.007 → 0.04. Kept 0.05. The term is small (α·KL ≈ 0.002 against a loss of about 0.2), so a
  null result would point first at α. The magnet adds about 30-50% per update in an isolated timing test.
- [x] 2.2 Run `MMD64` under `caffeinate -i` with the sandbox off: training, the gift audit (seed 2, 40 per colour),
  ladders at seeds 0 and 1, and 400 games vs B64L and B64.
- [x] 2.3 Run `EXPLOIT` against MMD64 and against B64L (200 updates each), and record the mean `pool_score` over the
  last 50 updates.
- [x] 2.4 Write `experiments/mmd/outcome.md`: strength, exploitability, the magnet's dials and health against B64L, and
  the verdict.

## 3. Comprehension check with owner

- [ ] 3.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*): the spec's two-move row (learner
  (0.8, 0.2), magnet (0.5, 0.5), α 0.05) gives the KL and the added loss; then one magnet step at rate 0.02 from 1.0
  toward 2.0. Then *Explain back*: why a magnet that trails the learner differs from the fixed prior anchor that failed
  in workshop 4, and what the exploitability test measures that the ladder does not. Record demonstrated understanding
  in `learning/records/`.
