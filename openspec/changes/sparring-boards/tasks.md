## 1. Sparring boards

- [x] 1.1 Add `src/training/sparring.py` with `SparringBoards` (board ids, per-game learner colour, `learner_mask`,
  `redraw`, `engine_actions` via python-chess `SimpleEngine` with `UCI_LimitStrength`/`UCI_Elo` clamped to the
  engine range, `close`). Verify with unit tests in `tests/training/test_sparring.py`:
  - the colour is redrawn only on the finished board;
  - the mask is False exactly where the engine is to move;
  - the engine reply is a legal action id for the board's FEN, using the real `stockfish` binary on 1.e4;
  - `sparring_elo` 1000 plays at 1320.
- [x] 1.2 Add `sparring_boards`, `sparring_elo`, `sparring_movetime` to `src/configs/train_default.yaml`, off by
  default, with a comment on what each controls. Add `resolve_sparring` in `src/entrypoints/train.py`:
  - boards come after the pool boards;
  - refuse when the board counts exceed `num_envs`, when the network is not shared, or when `env_type` is not
    sync;
  - record the Elo actually used.
  Verify with tests for the SPAR layout (boards 9-11), the too-many-boards error, and `sparring_boards` 0
  returning None.

## 2. Rollout integration

- [x] 2.1 In `src/model/training.py`:
  - combine the pool and sparring learner masks;
  - take engine actions for sparring boards where the learner is not to move, with neutral bookkeeping;
  - score finished sparring games and redraw colours.
  Pass `sparring` through `train()`, close the engine at the end, and add `metrics.add_sparring_result` plus the
  `sparring_games`/`sparring_score` log fields. Verify with a test:
  - a scripted Fool's-mate sparring game puts exactly the learner's 2 plies in the batch, the last with the loss
    reward;
  - the existing rollout and pool tests pass unchanged.
- [x] 2.2 Run the full test suite (`.venv/bin/python -m pytest -q`) and a 5-update smoke run with the SPAR
  layout. Verify that `sparring_games` > 0 appears in the log and the time per update rises by about 2 s or less.

## 3. Experiment SPAR

- [x] 3.1 Measure the baseline: `scripts.probe_gift_moves --ckpt experiments/human-pretraining/DATA4_256
  --games 100`, against Stockfish and with `--opponent prior`. Verify that both JSONs are written under
  `experiments/sparring/`.
- [x] 3.2 Write `experiments/sparring/run_spar.sh`:
  - DATA4_256 + 600 with the recipe (`bn_refresh false`, rehearsal 0.5, flat lr 1e-4, guards on, prior
    `slhi4_256`);
  - `opponent_pool_boards=2 opponent_pool_size=4 opponent_pool_sampling=uniform sparring_boards=3`;
  - then the evaluations: the gift probe (both opponents), 200-game head to head against DATA4_256, the 400-game
    ladder, and the gift audit.
  Launch it with the sandbox off (GPU). Verify that the run reaches update 600 or the alarm, and that every
  evaluation JSON exists.
- [x] 3.3 Write the SPAR results into `experiments/sparring/outcome.md` against the baseline and the proposal's
  "increase" rule. Verify that the table has the gift rate, the positive-advantage share of gifts, the head to
  head, the ladder, and `sparring_score` over the run.

## 4. PLAIN (only if SPAR shows an increase)

- [x] 4.1 If SPAR meets the increase rule, run PLAIN with the same driver and `sparring_boards=0
  opponent_pool_boards=5`, then SPAR vs PLAIN over 200 games. Verify that the outcome records the verdict. If
  SPAR does not meet the rule, record that PLAIN was skipped and why.

- [x] 4.2 (Skipped 2026-09-29: SPAR vs PLAIN 0.49, the condition was not met.) Only if SPAR beats PLAIN head to head: implement adaptive strength (`sparring_raise_score`,
  `sparring_raise_step`, `sparring_window`; off by default; `sparring_elo` in each log entry). Verify with tests
  for both spec scenarios (a raise after a full window of 0.56; no raise after 150 games at 0.70) and that the
  engine is reconfigured.
- [x] 4.3 (Skipped: 4.2 not done.) Only if 4.2 was done: run LONG_SPAR (SPAR + 1,500 updates, 3 sparring boards, window 200, threshold
  0.55, step 50) with the same evaluations, and compare with CONTROL600 at 2,100. Verify that the outcome lists
  every raise (update, Elo) and the ladder, head to head and gift numbers.

## 5. Comprehension check with owner

- [x] 5.1 Comprehension check with owner (CLAUDE.md task type *Review the diff*). Paste the rollout branch that
  masks engine plies and ask what would happen if an engine ply leaked into the batch, and at which line it would
  leak. Then *Diagnose from symptoms*: given SPAR's `sparring_score` curve, the owner names what to inspect first.
  Record demonstrated understanding in `learning/records/`.

> Closed 2026-10-12 on the owner's decision ("just flip the checks"): the 3 open task(s) above were ticked without being done. Comprehension checks are left to the workshops; skipped or overtaken experiments are superseded by later recipes. No learning record was written.
