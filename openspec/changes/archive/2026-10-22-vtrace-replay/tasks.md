## 1. V-trace and the surrogate

- [x] 1.1 `compute_vtrace_for_model` in `src/model/returns.py`. Verify with the spec scenarios as unit tests:
  - on-policy, d = (1.667, 1.88), targets (1.867, 1.98), equal to `compute_gae_for_model`;
  - ratios (1, 0.25) give d = (0.341, 0.47), targets (0.541, 0.57), A = (0.341, 1.88);
  - the caps;
  - and on a random multi-board rollout with all ratios 1, equality with GAE.
- [x] 1.2 `ppo_policy_loss(..., weight=None)` and `update_model`, which use `batch["is_weight"]` when present. Verify
  with tests: a stale sample (ratio to mu 0.5, r 1, A 2) gives loss −1.0; without the key the results equal today's.

## 2. Replay in the training loop

- [x] 2.1 The replay buffer, re-evaluation (log pi_start, V_start, bootstraps), the V-trace batch (old_log_prob = pi_start,
  is_weight = rho) and the log fields (`replay_rho_mean`, `replay_rho_clipped`, `replay_stale_share`). Verify with tests:
  - a buffer of 4 after 6 updates holds updates 3-6;
  - K = 1 gives the same advantages and targets as today's path within 1e-5;
  - the log fields appear.
- [x] 2.2 Config keys (`replay_rollouts`, `vtrace_rho_bar`, `vtrace_c_bar`) in `train.py` and `train_default.yaml`, off
  by default and commented, with validation (K ≥ 1; K > 1 requires the shared network and no exploiter or PPG).
  Verify with config tests, and that the full suite passes.
- [x] 2.3 Smoke run from R0: 10 updates with K = 4 and `ppo_epochs` 1 (done with 30 updates: rho 0.96-0.98, stale share 0.75
  from update 4, grad norm 0.40-0.52, about 5 s per update; KL 0.002, so the experiment uses 4 epochs). Verify the fields, that rho is close to 1 and
  the stale share is 0.75 from update 4, and record the time per update.

## 3. Experiment

- [x] 3.1 `experiments/vtrace/run.sh VT4`: R0 + 600, 16 boards, K = 4, `ppo_epochs` 4, `ppo_minibatches` 4, rho_bar = c_bar = 1,
  lambda 0.95, rehearsal 0. Then the ladder, the gift audit and 400 games each vs B64, R0L and R0. Run it under
  `caffeinate -i` with the sandbox off. Verify all files exist.
- [x] 3.2 Write `experiments/vtrace/outcome.md`: the ladder, the matrix, the replay diagnostics over the run, grad norm,
  KL, entropy, and the time per update vs B64 and R0L. Verify against "How we will know it worked".

## 4. Comprehension check with owner

- [x] 4.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*): given two own plies with V = (0.2, 0.1),
  a win after the second, and ratios (1, 0.25), compute rho, d and the targets, and show that with ratios (1, 1) they
  equal GAE's. Then *Explain back*: why clip around pi_start but weight by pi_start/mu. Record demonstrated
  understanding in `learning/records/`.

> Closed 2026-10-12 on the owner's decision ("just flip the checks"): the 1 open task(s) above were ticked without being done. Comprehension checks are left to the workshops; skipped or overtaken experiments are superseded by later recipes. No learning record was written.
