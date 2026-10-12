## 1. Data

- [x] 1.1 Add `--whole-games` to `scripts/prepare_games.py` (every ply, in order, with `game`, `ply` and `last`
  arrays; held-out rows also store `fen` and `uci`; split by game). Verify with a test on the existing in-test PGNs:
  rows are consecutive within a game, `last` is set on the final ply, z is from the mover's side, and the successor
  rule handles a gap.
- [x] 1.2 Prepare `data/games/human_whole_{train,eval}.npz` from 2026-07 (≥ 2000 Elo, about 12M positions). Run it on
  CPU while the GPU is idle. Verify the row counts, and that ≥ 99% of non-last rows have a successor.

## 2. Critic

- [x] 2.1 `scripts/iql_critic.py`: the critic loaded from VFIT with a zeroed Q layer, the two-player TD target, the
  expectile V loss, the Polyak target, the `last`/successor handling, logging (TD loss, V loss, mean Q, mean V) and
  saving of the target critic. Verify with the spec scenarios as unit tests:
  - mid-game target −0.495;
  - terminal targets 1.0 and −0.25;
  - expectile costs 0.175 and 0.075;
  - minimiser 0.4 at τ 0.7 and 0 at τ 0.5;
  - Polyak 0.995;
  - a gap row excluded.
- [x] 2.2 `scripts/iql_diagnose.py` (V's explained variance against z; Q_target − V for gift moves vs safe moves).
  Verify with a test that the output fields exist, on a tiny critic and three positions including a known hanging-piece
  move.
- [x] 2.3 Smoke run: 50 critic steps on CPU from VFIT, then the diagnostic on 200 held-out positions. Verify the losses
  are finite, a checkpoint saves and reloads, and record the time per step.

## 3. Policy extraction

- [x] 3.1 `pretrain_human.py --iql-critic --iql-beta --iql-max-weight`: the frozen target critic and the weight
  through `awr_weights`. Verify with the spec scenarios as unit tests (w = (1.635, 0.365) and the clip case
  (1.980, 0.020)), and that critic parameters are unchanged after 3 steps. The full suite passes.
- [x] 3.2 Smoke run: 50 IQL policy batches from VFIT with the smoke critic. Verify the weight diagnostics are logged.

## 4. Experiment

- [x] 4.1 Write `experiments/offline-rl/run_iql.sh` (C7 → IQL7, C9 → IQL9, diagnostics, ladders, a 400-game matrix
  between BC1, AWR1, IQL7 and IQL9) and launch it under `caffeinate -i` with the sandbox off. Verify every checkpoint,
  diagnostic, `elo.json` and the matrix exist.
- [x] 4.2 Add an IQL section to `experiments/offline-rl/outcome.md`: critic diagnostics vs VFIT, weight diagnostics,
  held-out top-1, ladders, the matrix, and the verdict against "IQL helps". Verify every row of the proposal's "How we
  will know it worked".
- [x] 4.3 (Skipped 2026-10-07: IQL7 0.48 and IQL9 0.51 vs AWR1, ladders 1238/1222 < 1248; the critics stayed near zero after one pass.) Only if an IQL arm meets the rule: the RL recipe from it, as in awr-pretraining task 2.3, compared with
  RLAWR (1328). Otherwise record that it was skipped and why.

- [x] 4.4 Follow-up (2026-10-08, owner: "okay"): is the critic under-trained? Add `--rows` and `--epoch-checkpoints` to
  `iql_critic.py` (test: a cut game's last kept row drops out). Train C9X: tau 0.9, 5 passes over the first 2.3M rows,
  with the diagnostic after each pass. No policy. Verify that `diag_C9X_e1..e5.json` exist, and record the trend in
  outcome.md.

## 5. Comprehension check with owner

- [x] 5.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*):
  - given Q_target values (+1, −1) for two equally frequent moves, find V for τ = 0.5, 0.7 and 0.9 from the expectile
    condition, then run the loss minimiser and compare;
  - compute the Q target for a mid-game move with V(s') = 0.5 and explain the sign.

  Then *Explain back*: why a target network, and why IQL only evaluates moves humans actually played. Record
  demonstrated understanding in `learning/records/`.

> Closed 2026-10-12 on the owner's decision ("just flip the checks"): the 1 open task(s) above were ticked without being done. Comprehension checks are left to the workshops; skipped or overtaken experiments are superseded by later recipes. No learning record was written.
