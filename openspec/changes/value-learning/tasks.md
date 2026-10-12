## 1. Model and value loss

- [x] 1.1 `ChessPolicyProbs` gains `value_bins`, `value_min`, `value_max` and the forward options `detach_value`
  and `return_value_logits`; with bins, V = the expected bin centre. `architecture_of` reads `value_bins`, and a
  loader copies shape-matching tensors (a scalar checkpoint fills a binned model except `value_head.6`). Verify
  with tests:
  - a PLAIN2-shaped scalar checkpoint loads into a 51-bin model with an identical policy on a fixed position;
  - a certain-bin prediction gives V within half a bin of the centre;
  - old checkpoints still load as scalar.
- [x] 1.2 `value_loss(...)`: MSE for 1 bin, HL-Gauss CE otherwise (normal CDF at the edges, sigma = ratio x
  width, clipped, renormalised). Verify with the spec scenario tests (target 0.0: symmetric, centre bin ≈ 0.50,
  mass within ±3 bins), and that `update_model` uses it (the existing update tests pass unchanged for 1 bin).

## 2. Training loop

- [x] 2.1 Log `mean_value_explained_variance` from the learner batch before each update. Verify with the spec's
  perfect/useless scenario (1.0 and 0.0).
- [x] 2.2 PPG: `detach_value` in the policy phase; `src/training/ppg.py` with the buffer and the auxiliary phase
  (frozen pi_start per minibatch, value loss + beta_clone x KL); phases after every `ppg_interval`-th update; log
  `ppg_phases`, `ppg_value_loss`, `ppg_policy_kl`. Verify with tests:
  - the trunk and policy head are unchanged by a value-only policy-phase step;
  - phases run after updates 32, 64 and 96 of 100;
  - an auxiliary phase on targets of +2 raises V and keeps `ppg_policy_kl` < 0.01.
- [x] 2.3 Warm-up: during the first `value_warmup_updates` updates only the value head trains (no policy loss,
  rehearsal or SIL). Config keys for all of section 1-2 are in `train_default.yaml`, off by default, each
  commented, with init-from loading through the shape-matching loader. Verify with a test: policy probabilities
  on a fixed position are identical before and after 3 warm-up updates. The full suite passes.
- [x] 2.4 `scripts/value_calibration.py` (the calibration check on a `--dump` file). Verify that it reproduces
  `calibration_PLAIN2_prior.txt` on the saved PLAIN2 dump.
- [x] 2.5 Smoke runs of 5 updates from PLAIN2: PPG with `ppg_interval=2`, so a phase runs, and HLG with
  `value_warmup_updates=2`. Verify that the log fields appear, that the policy KL during warm-up and in the
  auxiliary phase is about 0, that a binned checkpoint is saved and reloads, and the time per update.

## 3. Experiments

- [x] 3.1 Write `experiments/value/run_value.sh` (PPG | HLG | PLAIN3 from PLAIN2 + 600, recipe unchanged). The
  evaluations are:
  - the gift probe (Stockfish, and the prior with `--dump`), then the calibration script;
  - 200 games head to head vs PLAIN2;
  - the gift audit;
  - the 400-game ladder.
  Run PPG, then HLG, back to back with the sandbox off. Verify that both finish and every evaluation file exists.
- [x] 3.2 Write `experiments/value/outcome.md`: explained variance over the run, calibration (correlation, mean
  gap), head to head, ladder, gifts, and PPG's per-phase policy KL. Verify every row of the proposal's "How we
  will know it worked".
- [x] 3.3 (Skipped 2026-09-30: PPG 0.52 / 1322 and HLG 0.55 / 1295 do not meet the rule.) Only if PPG or HLG meets the increase rule: run PLAIN3 and the matches against it (the verdict).
  Otherwise record that it was skipped and why.

## 4. Comprehension check with owner

- [x] 4.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*): given 3 bins over [−1, 1] and a
  target of 0.2, work out the HL-Gauss target distribution with sigma = 0.75 bins, then run `value_loss`'s helper
  and compare. Then *Explain back*: why PPG needs the clone term. Record demonstrated understanding in
  `learning/records/`.

> Closed 2026-10-12 on the owner's decision ("just flip the checks"): the 1 open task(s) above were ticked without being done. Comprehension checks are left to the workshops; skipped or overtaken experiments are superseded by later recipes. No learning record was written.
