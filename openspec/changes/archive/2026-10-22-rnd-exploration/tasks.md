## 1. RND module

- [x] 1.1 `src/training/rnd.py`: the target and predictor CNNs, the observation normaliser (running mean/std, clip
  ±5), the intrinsic-return normaliser (gamma_I 0.99), `novelty(obs)` and `train(obs)`. Verify with tests:
  - the target is unchanged after training;
  - repeated positions fall below half their starting error, and a fresh position stays above them;
  - the normalised novelty has a running std of about 1.
- [x] 1.2 The bonus per learner move (the next state on the same board, 0 at game end, puzzle boards and opponent plies
  excluded) added into `step.penalty`. Verify with a test on a 3-board synthetic rollout: coef 0.01 and novelty 2.0
  gives 0.02, a game-ending move gives 0, an opponent ply gives 0.

## 2. Training loop and config

- [x] 2.1 Wire it into `run_chess_training`: the bonus after collection, the predictor step after the update, the log
  fields, and `distinct_positions` for every run. Config keys `rnd_coef`, `rnd_predictor_fraction` and `rnd_lr` in
  `train.py` and `train_default.yaml`, off by default and commented. Verify with config tests, and that the full suite
  passes.
- [x] 2.2 Smoke run from R0: 10 updates with 64 boards and coef 0.01 (done: per game 0.019 → 0.003, novelty 0.075 → 0.017;
  distinct_positions about 0.98 with and without RND, so it is uninformative within a rollout; coef raised to 0.5). Verify the fields, that `rnd_reward_per_game` is
  ≤ 0.5, and record the time per update. Also run 5 updates without RND to get B64's `distinct_positions` baseline.

## 3. Experiment

- [x] 3.1 `experiments/rnd/run.sh`: RND64 = R0 + 600, B64 layout, `rnd_coef` 0.5, then the ladder, the gift audit
  and 400 games vs B64 and R0. Run it under `caffeinate -i` with the sandbox off. Verify all files exist.
- [x] 3.2 Write `experiments/rnd/outcome.md`: strength, entropy and `distinct_positions` vs B64, the bonus per game,
  gifts, and the verdict.

## 4. Comprehension check with owner

- [x] 4.1 Comprehension check with owner (CLAUDE.md task type *Explain back*): why the bonus for an opening falls as
  self-play keeps returning to it, and why a fixed random target avoids the noisy-TV problem. Then *Trace by hand*:
  coef 0.01 with novelties (2.0, 0.5, 0 at game end) → the three bonuses. Record demonstrated understanding in
  `learning/records/`.

> Closed 2026-10-12 on the owner's decision ("just flip the checks"): the 1 open task(s) above were ticked without being done. Comprehension checks are left to the workshops; skipped or overtaken experiments are superseded by later recipes. No learning record was written.
