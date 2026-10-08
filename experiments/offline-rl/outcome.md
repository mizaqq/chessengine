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

# IQL (2026-10-07, change iql-pretraining)

The critics were trained on whole July-2026 games: 11.4M positions, 151,576 games, 100% of non-last rows have a
successor. 1 epoch, about 44.5k steps, about 2.3 h each. The policies are VFIT + 1 epoch on the hi4 data, as for BC1 and
AWR1.

| | V explained variance (held-out) | Gift Q−V | Safe Q−V | Gift − safe | Raw weight | Effective fraction | Ladder (95%) |
|---|---|---|---|---|---|---|---|
| VFIT | 0.084 | — | — | — | — | — | (prior) |
| C7 → IQL7 (tau 0.7) | 0.071 | −0.015 | −0.009 | −0.006 | 0.98 | 0.989 | 1238 (1205-1269) |
| C9 → IQL9 (tau 0.9) | 0.071 | −0.043 | −0.025 | −0.018 | 0.94 | 0.983 | 1222 (1187-1254) |
| BC1 / AWR1 (reference) | 0.089 | | | | — / 1.58 | 1.0 / 0.66 | 1225 / 1248 |

The gift diagnostic covers 20k held-out moves, of which 1,032 are gifts by the classifier.

Matrix (400 games per pairing, seed 71, `matrix_iql.json`): IQL7 vs BC1 0.55, IQL9 vs BC1 0.54, IQL7 vs AWR1 0.48,
IQL9 vs AWR1 0.51, IQL9 vs IQL7 0.52. This round BC1 vs AWR1 was 0.49; over 800 games AWR1 vs BC1 is 0.53.

## Readings
- **IQL does not meet the rule:** 0.48 and 0.51 vs AWR1, and ladders 1238 and 1222 against AWR1's 1248. Task 4.3 (RL from
  IQL) is skipped.
- **The critics learned almost nothing in one pass.**
  - Advantages are about ±0.02, so the weights are about exp(3 × 0.02) ≈ 1. The effective fraction is 0.98-0.99, which
    makes IQL7 and IQL9 practically behaviour cloning.
  - Their 0.54-0.55 vs BC1 is within 2 SE, and the same round put AWR1 level with BC1.
  - V's explained variance (0.071) is no better than VFIT's.
  - Gifts are only marginally below safe moves (−0.006 and −0.018). The higher tau widens the gap, as the expectile
    should.
- **Why:** one-step TD has to carry each game's result back about 75 plies through bootstrapped targets. The paper
  trains about 1M steps (many passes over its data); one pass leaves Q and V near their zero start (mean Q and V about
  0.01-0.03 throughout the log). The Q loss fell (0.096 → 0.004-0.02), but mostly by predicting about 0.
- **Process note:** the C7 diagnostic (at 13:47) already showed the under-training. The driver went on to C9 and IQL9
  without a pause, as written; Claude had said it would check C7 at about 13:30 and did not.

## Follow-up: is the critic under-trained? (C9X, 2026-10-08)

C9X uses tau 0.9 and the VFIT start: 5 passes over the first 2.3M whole-game rows (30,523 games). That is about 45k
steps, the same as C9, but each transition is seen 5 times. The diagnostic ran after each pass on the same 20k held-out
moves.

| Pass | V explained variance | Gift Q−V | Safe Q−V | Gift − safe |
|---|---|---|---|---|
| 1 | 0.009 | −0.017 | −0.013 | −0.004 |
| 2 | 0.040 | −0.034 | −0.021 | −0.013 |
| 3 | 0.055 | −0.043 | −0.025 | −0.017 |
| 4 | 0.060 | −0.047 | −0.027 | −0.020 |
| 5 | 0.063 | −0.058 | −0.031 | **−0.027** |
| C9 (1 pass, 11.4M rows) | 0.071 | −0.043 | −0.025 | −0.018 |

## Readings
- **Under-training confirmed.** Both curves still rise at pass 5 with no plateau. Repeated passes carry the results back
  through the games: the gift gap grows steadily and passes C9's at pass 4.
- **The signal is still tiny for the policy step.** A gap of −0.027 at beta 3 means gifts get about exp(−0.08) ≈ 8% less
  weight than safe moves. To steer the policy the gap would need to be several times larger, which means many more passes:
  the paper's about 1M steps would take about 45 h here. V's explained variance (0.063, on 30k games) is still below
  VFIT's 0.084.
- **Verdict:** IQL learns the right thing (it ranks gifts below safe moves, more so with more training and with a higher
  tau), but too slowly for this compute budget to change play. No policy was trained from C9X.
