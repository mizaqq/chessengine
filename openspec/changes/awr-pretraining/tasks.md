## 1. Pretraining options

- [x] 1.1 Add `--init-from` to `scripts/pretrain_human.py` (shape from the checkpoint, all weights loaded, fresh
  Adam). Verify with a test: before any step, policy probabilities on a fixed position equal the source checkpoint's.
- [x] 1.2 Add `--value-only` (the value loss on a detached trunk). Verify with a test: after 3 steps the policy
  probabilities are identical and V has changed.
- [x] 1.3 Add the AWR weight (`--awr-beta`, `--awr-max-weight` 20; clip, then normalise to mean 1; no gradient
  through the weight). Verify with the spec scenarios as unit tests:
  - beta 1 gives (1.762, 0.238);
  - the clipping case gives (1.987, 0.013);
  - beta 1000 gives weights within 0.01 of 1;
  - the default loss of 1.050 is unchanged without AWR.
- [x] 1.4 Log the mean raw weight, the clip fraction and the effective sample fraction (spec: 0.633 and 1.0), plus
  the value explained variance in held-out evaluation. Verify with a test, and confirm that the full suite passes.
- [x] 1.5 Smoke runs of 50 batches each from `slhi4_256`: value-only, BC and AWR with beta 1. Verify the log fields
  appear, a checkpoint saves and reloads through `load_models`, and record the time per batch.

## 2. Experiment

- [x] 2.1 Write `experiments/offline-rl/run.sh`:
  - VFIT (0.25 epoch value-only, from `slhi4_256`);
  - BC1, AWR1 and AWR05 (1 epoch each from VFIT, lr 1e-4, seed 0);
  - a 400-game ladder for each;
  - 400 games per pairing between `slhi4_256`, BC1, AWR1 and AWR05.

  Launch it after B64L finishes, with the sandbox off. Verify that every checkpoint, `elo.json` and the matrix file
  exist.
- [x] 2.2 Write `experiments/offline-rl/outcome.md`:
  - VFIT's explained variance;
  - the weight diagnostics per arm;
  - held-out top-1 and CE;
  - the ladders and the matrix;
  - the verdict against the proposal's "AWR helps" rule.

  Verify every row of "How we will know it worked".
- [x] 2.3 Only if an AWR arm meets the rule: run the RL recipe (R0 settings, 64 boards if B64L confirms it, 600
  updates) from the best AWR arm and from BC1, and compare the ladders. Otherwise record that it was skipped and why.

## 3. Comprehension check with owner

- [x] 3.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*): given 2 positions with z = (+1, −1),
  V = (0.8, −0.2) and beta 1, compute the raw weights, the clipped weights, the normalised weights and the effective
  sample fraction, then run the weight function and compare. Then *Explain back*: why normalising the weights keeps
  the comparison with BC1 fair, and what beta → ∞ and beta → 0 turn AWR into. Record demonstrated understanding in
  `learning/records/`.

> Closed 2026-10-12 on the owner's decision ("just flip the checks"): the 1 open task(s) above were ticked without being done. Comprehension checks are left to the workshops; skipped or overtaken experiments are superseded by later recipes. No learning record was written.
