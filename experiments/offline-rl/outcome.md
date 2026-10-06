# Offline RL: AWR on the human games (2026-10-06, change awr-pretraining)

All arms fine-tune VFIT (slhi4_256 with a value-head-only fit, policy bit-identical) for 1 epoch on the four-month
data (11.4M positions), lr 1e-4, seed 0.

| Arm | Held-out top-1 | Held-out CE | Value EV | AWR raw weight | Effective fraction | Ladder (95%) |
|---|---|---|---|---|---|---|
| slhi4_256 (prior) | 0.493 | 1.595 | ~0.07 | — | — | 1140 (1097-1177) |
| VFIT | 0.493 | 1.595 | 0.084 | — | — | (= prior) |
| BC1 | 0.505 | 1.548 | 0.089 | — | 1.0 | 1225 (1188-1255) |
| **AWR1** (beta 1) | 0.504 | 1.554 | 0.089 | 1.58 | 0.66 | **1248 (1216-1278)** |
| AWR05 (beta 0.5) | 0.504 | 1.558 | 0.088 | 3.74 | 0.48 | 1241 (1208-1270) |

No weight was ever clipped at 20.

Matrix (400 games per pairing, seed 61, `matrix.json`; the score is the row against the column):

|  | SL4 | BC1 | AWR1 | AWR05 |
|---|---|---|---|---|
| SL4 | - | 0.37 | 0.35 | 0.35 |
| BC1 | 0.63 | - | 0.45 | 0.50 |
| AWR1 | 0.65 | 0.55 | - | 0.52 |
| AWR05 | 0.65 | 0.50 | 0.48 | - |

## Readings
- **The surprise: one low-lr epoch of plain cloning is worth about +85 Elo.**
  - BC1 ladders 1225 vs the prior's 1140, and scores 0.63 head to head.
  - The prior was trained at a constant lr of 1e-3. A pass at 1e-4 acts like the learning-rate decay it never had.
  - This is a lever separate from AWR.
- **AWR1 meets the rule:** 0.55 vs BC1 over 400 games (about 2 SE). Its ladder is +23, with the CIs overlapping.
  Copying the winners' moves a little more helps a little.
- **AWR05 does not.** It scored 0.50 vs BC1 and 1241 on the ladder. A sharper weighting (effective fraction 0.48) throws
  away more data for no extra gain.
- **V stayed nearly useless.** Explained variance was 0.084 after VFIT. The advantage is close to z − constant, so AWR here is
  essentially reward-weighted cloning ("weight moves by their game's result"). IQL's better value estimate is the obvious next
  step.
- **Imitation is the same across arms** (top-1 0.504-0.505). AWR changes *which* moves it copies, not how well.
- **Timing:** BC1 took 11.5 h because the Mac slept overnight ("Dark Wake Thermal Emergency" in `pmset -g log`), which likely also
  explains the R05L and B64L slowdowns. Drivers now run under `caffeinate -i`.
- **Task 2.3 is running:** the RL recipe (64 boards, rehearsal 0.5, λ 0.95, 600 updates) from BC1 and from AWR1, then 400 games
  between them.

## Task 2.3: RL from both priors (2026-10-06)

Recipe: 64 boards, gae_lambda 0.95, rehearsal 0.5, 600 updates; each run's own start was its opponent prior.

| Run | Start (ladder) | Ladder after RL (95%) | Gain | human_top1 | Entropy |
|---|---|---|---|---|---|
| RLBC | BC1 (1225) | 1307 (1274-1336) | +82 | 0.488 | 0.39 |
| RLAWR | AWR1 (1248) | 1328 (1298-1356) | +80 | 0.490 | 0.39 |

RLBC vs RLAWR: 0.51 over 400 games (`matrix_rl.json`).

## Readings
- **AWR's head-start does not survive RL as a measurable edge.** The ladder gap stays about +21, but the CIs overlap and the
  match is even (0.51). RL adds the same +80 to both priors. If the edge is real, it is too small to resolve here.
- **Verdict for the change:** AWR as reward-weighted cloning, with V nearly constant, gives a small edge to the prior (0.55)
  and none after RL. A better V (IQL) is the version of offline RL that could separate.
- Per-update KL was 0.004-0.005, about half of the RL-from-RL runs, with rehearsal on and the 64-board batch. Both runs were
  healthy, with no alarm.
