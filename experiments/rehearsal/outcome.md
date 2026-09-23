# Rehearsal arms (change rehearsal-ppo) — 2026-09-22 evening

Question: does mixing the supervised human-move loss into every PPO step (InstructGPT PPO-ptx)
stop the forgetting that every anchor missed (human top-1 0.481 -> 0.43 after 50 updates, 0.37 by
the alarm; experiments/anchor/fixed_drift.json)?

## REHEARSE — alarm at 250; rehearsal held the human knowledge for 100 updates, then PPO destabilised

| update | human_top1 | human_kl_prior | prior_score | game entropy | rehearsal CE | per-update KL |
|---|---|---|---|---|---|---|
| 50 | 0.463 | 0.12 | 0.69 | 0.43 | 1.62 | 0.013 |
| 100 | 0.457 | 0.18 | 0.68 | 0.43 | 1.67 | 0.013 |
| 150 | 0.411 | 0.43 | 0.57 | 0.38 | 1.96 | 0.033 |
| 200 | 0.349 | 0.64 | 0.18 | 0.52 | 2.27 | 0.050 |
| 250 | 0.314 | 0.81 | 0.17 | 0.61 | 2.32 | 0.035 (alarm) |

Reference (unanchored arms, fixed_drift.json): human_top1 0.43 at 50, ~0.42 at 100, 0.38 at 200;
KL 0.30 / 0.36-0.65 / 0.73.

Kept weights: update 150. Evals: mate-in-1 0.31, finishes 0.49/0.27/0.16, gifts/100 mate 1.59
material 6.4. Ladder (40 games/level): +4 =2 -34 at 1320, fit 1060 (961-1141). Matrix (200 games,
seed 16, row score): ZD 0.573, DECAY 0.568, prior 0.437, REHEARSE 0.423 (vs prior 0.46, DECAY
0.36, ZD 0.44).

Reading:
1. Rehearsal did what the anchors could not, for 100 updates: human_top1 0.463 / 0.457 and KL
   0.12 / 0.18 at 50 / 100 are the best forgetting numbers of any RL arm (unanchored: 0.43 / 0.42,
   KL 0.30 / 0.4-0.6), with prior_score 0.68-0.69 — learning without forgetting, as PPO-ptx
   promises.
2. From 150 the run destabilised: per-update KL 0.013 -> 0.033 -> 0.050 with the guard cutting
   every update to one pass, the rehearsal CE *rising* from 1.62 to 2.32 while being trained on
   (the optimizer is no longer descending that loss), game entropy rising 0.38 -> 0.61 (the policy
   flattening everywhere), human_top1 falling below the unanchored arms, prior_score 0.18. The same
   signature as KLPRIOR (from 200) and ZD (from 100-150): every arm that adds a second gradient
   term to the PPO step blows the trust band after 100-200 updates; the pure arms drift slowly
   instead. A rising CE on data you are fitting is an optimizer-instability tell, not forgetting.
3. Hypotheses for the instability (untested): the combined gradient's scale drifts and Adam's
   step (lr 1e-4 flat) becomes too large for the sharpened policy; DECAY (lr halving) was the one
   dial that postponed every collapse. Next arm: REHEARSE + DECAY's schedule (REHEARSE_D), and log
   the gradient norm.
Prediction check: Claude predicted alarm > 450 / never, human_top1 >= 0.46 at 600 — wrong; right
that rehearsal protects the human domain while PPO is stable.
Recipe: LONG256X's, plus `rehearsal_coef 0.5`, 256 human positions per minibatch step from a 400k
subset of the training split; `human_top1` / `human_kl_prior` on 6,000 fixed eval positions.
Owner's prediction: (not given).
Claude's prediction: alarm later than 450 or never; human_top1 >= 0.46 at 600; mean_rehearsal_ce
near 1.9 throughout; ladder at or above DECAY (998 on 400 games). Failure mode to watch: prior_score
pinned at ~0.5 with human_top1 ~0.48 = the rehearsal term dominates and RL adds nothing.

## Night 1 (2026-09-22 evening): REHEARSE_D (coef 0.5 + lr decay), REHEARSE_C1 (coef 1.0 + lr decay) — both alarm at 200

| arm | update | human_top1 | human_kl | prior_score | entropy | rehearsal CE | per-update KL | grad norm (pre-clip) |
|---|---|---|---|---|---|---|---|---|
| REHEARSE_D | 50 | 0.463 | 0.12 | 0.69 | 0.43 | 1.62 | 0.013 | 0.99 |
| | 100 | 0.457 | 0.18 | 0.68 | 0.43 | 1.67 | 0.013 | 1.03 |
| | 150 (lr 5e-5) | 0.407 | 0.43 | 0.47 | 0.35 | 2.00 | 0.019 | 1.53 |
| | 200 (lr 2.5e-5) | 0.292 | 1.07 | 0.18 | 0.50 | 2.64 | 0.053 | 2.53 |
| REHEARSE_C1 | 50 | 0.456 | 0.16 | 0.66 | 0.43 | 1.60 | 0.012 | 1.31 |
| | 100 | 0.445 | 0.23 | 0.65 | 0.41 | 1.64 | 0.013 | 1.39 |
| | 150 | 0.368 | 0.65 | 0.30 | 0.45 | 2.15 | 0.043 | 2.48 |
| | 200 | 0.289 | 1.03 | 0.17 | 0.64 | 2.55 | 0.040 | 3.97 |

Kept weights: update 100 in both. Ladder (40/level): REHEARSE_D +6 =2 -32, fit 1077 (972-1154);
REHEARSE_C1 +4 =5 -31, fit 1060 (979-1130). Matrix (200 games, seed 17, row score): REHEARSE_C1
0.554, REHEARSE_D 0.549 (vs prior **0.70**, DECAY 0.49, ZD 0.54), DECAY 0.514, ZD 0.504, prior 0.378.

Reading:
1. REHEARSE_D at update 100 is the best checkpoint so far by every measure at once: least
   forgetting of any RL arm (human_top1 0.457, KL 0.18), 0.70 against the prior over 200 games,
   even with DECAY and ZD, ladder fit 1077 (40 games; 400-game ladder running).
2. The learning rate is not the cause of the break. REHEARSE_D repeats REHEARSE exactly to 100
   (same seed) and breaks at 150-200 with the lr already at 5e-5 -> 2.5e-5. The pre-clip gradient
   norm grows 1.0 -> 1.5 -> 2.5 -> 4.0 while it breaks, the rehearsal CE rises while trained on,
   and game entropy rises: a gradient term is growing. Candidates the 100-update probes could not
   see: the value loss on the shared trunk (MSE ~0.9 at coef 1.0) and the entropy bonus. Night 2:
   REHEARSE_V01 (value_coef 0.1), REHEARSE_ENT0 (entropy_coef 0).
3. Coefficient 1.0 vs 0.5: same story, slightly less forgetting early, breaks the same way.
Prediction check: Claude predicted REHEARSE_D holds to 600 — wrong again on stability; right that
rehearsal keeps the human knowledge while PPO is healthy.

## Night 2: REHEARSE_V01 (value_coef 0.1), REHEARSE_ENT0 (entropy_coef 0) — both alarm at 250

| arm | update | human_top1 | human_kl | prior_score | entropy | rehearsal CE | value loss | per-update KL | grad norm |
|---|---|---|---|---|---|---|---|---|---|
| V01 | 100 | 0.455 | 0.17 | 0.69 | 0.42 | 1.63 | 0.93 | 0.015 | 0.74 |
| | 150 | 0.434 | 0.30 | 0.57 | 0.38 | 1.74 | 0.88 | 0.018 | 0.90 |
| | 200 | 0.327 | 0.86 | 0.21 | 0.46 | 2.47 | 0.85 | 0.056 | 1.80 |
| | 250 | 0.222 | 1.65 | 0.06 | 0.50 | 3.75 | 0.73 | 0.031 | 4.71 |
| ENT0 | 100 | 0.452 | 0.17 | 0.73 | 0.44 | 1.64 | 0.78 | 0.014 | 0.91 |
| | 150 | 0.439 | 0.27 | 0.66 | 0.38 | 1.73 | 0.88 | 0.015 | 1.20 |
| | 200 | 0.357 | 0.70 | 0.38 | 0.41 | 2.32 | 0.79 | 0.048 | 1.89 |
| | 250 | 0.240 | 1.54 | 0.06 | 0.50 | 3.42 | 0.80 | 0.033 | 3.84 |

Kept weights: update 150 in both. Ladder (40/level): V01 989 (853-1074), ENT0 997 (871-1091).
Matrix (200 games, seed 18): REHEARSE_D 0.583 (vs prior 0.68, V01 0.55, ENT0 0.52), ENT0 0.515,
V01 0.492, prior 0.410.

**400-game ladder, REHEARSE_D (weights of update 100): +27 =8 -165 at 1320, +23 =7 -170 at 1400,
fit 1047 (996-1094)** vs prior 965 (906-1015) and DECAY 998 (942-1045). The first RL checkpoint
whose interval nearly clears the prior's: ~80 points, with rehearsal and only 100 updates.

Reading:
1. Neither the value loss nor the entropy bonus is the growing term: both arms break at 200-250
   exactly like REHEARSE_D, grad norm 0.7 -> 4.7, rehearsal CE 1.6 -> 3.7 on data being fitted,
   entropy up. Value loss itself stayed flat (0.73-0.93) while everything else diverged.
2. Every loss term has now been removed or scaled (KL anchor, rehearsal coef, value, entropy,
   lr) and the break survives, always after entropy falls to ~0.35-0.38 at update 150. The
   remaining suspect is not a loss term at all: the BatchNorm statistics refresh from the
   rollout's own observations each update. When the games narrow (entropy ~0.35, repeated lines,
   long draws), 1,024 highly correlated positions set every layer's normalisation; a bad estimate
   mis-normalises every input, human positions included, the loss rises everywhere, the gradient
   grows, and the policy flattens — a positive feedback that no loss coefficient can touch and
   that would also explain BROAD (odd position distribution, alarm at 100). Offline probe: three
   BN refreshes of the prior from its own rollouts, on 3,000 fixed human positions — sampled play
   KL 0.006 / top-1 0.479; sharpened T=0.3 0.005 / 0.477; near-greedy T=0.05 0.034 / 0.477. The
   refresh alone, even from near-greedy games, barely moves the network. If BN is involved it is
   only through the feedback with gradient steps, which the offline probe cannot reproduce; arm
   REHEARSE_NOBN (bn_refresh false) is the direct test.
3. Practical recipe now: rehearsal 0.5 + lr decay, stop at 100 (REHEARSE_D). The break is the
   research question; the checkpoint is usable.
Claude's prediction: REHEARSE_D keeps human_top1 >= 0.44 and prior_score >= 0.5 to 600 (no alarm),
ladder >= DECAY; REHEARSE_C1 keeps human_top1 >= 0.46 but prior_score sits nearer 0.5-0.6 (less RL
gain). If both still destabilise after 150, the step size is not the cause and the next suspect is
the combined objective itself (value loss on the shared trunk past 100 updates; PPG-style split).
Owner's prediction: (not given).

## Night 3: REHEARSE_NOBN (rehearsal 0.5 + lr decay + BatchNorm statistics frozen) — 600 updates, no alarm

| update | human_top1 | human_kl | prior_score | entropy | rehearsal CE | per-update KL | clip | grad norm |
|---|---|---|---|---|---|---|---|---|
| 50 | 0.466 | 0.08 | 0.62 | 0.48 | 1.57 | 0.009 | 0.05 | 0.90 |
| 100 | 0.467 | 0.09 | 0.61 | 0.49 | 1.55 | 0.007 | 0.06 | 0.92 |
| 150 | 0.470 | 0.09 | 0.73 | 0.48 | 1.54 | 0.005 | 0.02 | 1.00 |
| 200 | 0.470 | 0.11 | 0.70 | 0.47 | 1.55 | 0.003 | 0.02 | 0.99 |
| 300 | 0.470 | 0.10 | 0.71 | 0.46 | 1.52 | 0.003 | 0.01 | 0.96 |
| 400 | 0.475 | 0.09 | 0.72 | 0.47 | 1.54 | 0.002 | 0.01 | 1.22 |
| 500 | 0.475 | 0.11 | 0.72 | 0.45 | 1.52 | 0.002 | 0.00 | 1.00 |
| 600 | 0.474 | 0.10 | 0.73 | 0.45 | 1.52 | 0.002 | 0.01 | 1.07 |

Final weights (600). Evals: own-game mate-in-1 **0.67** (best of any arm), decisive 0.80, finishes
0.51/0.32/0.27. Ladder (40/level): +7 =2 -31 at 1320, fit **1137 (1056-1208)**. Matrix (200 games,
seed 19): REHEARSE_NOBN vs prior **0.71**, vs REHEARSE_D **0.63**; REHEARSE_D vs prior 0.67.

Reading:
1. The first run of the project that neither collapses nor forgets: human_top1 0.474 vs the
   prior's 0.481 after 600 updates (unanchored arms: 0.37), KL to the prior 0.10 throughout,
   prior_score 0.71-0.73 from update 150, entropy flat at 0.45-0.48, grad norm flat ~1.0, and the
   rehearsal CE *falling* (1.57 -> 1.52) instead of rising.
2. So the BatchNorm refresh from each rollout was the amplifier of every 150-250 break, through
   feedback with the gradient steps (the offline probe, which refreshed without training, saw
   only 0.03 nats): once the games narrow, the refreshed statistics drift, every layer is
   mis-normalised for every input, the loss rises everywhere, the gradient grows, the policy
   flattens, the games change again. Freezing the prior's SL statistics removes the loop. It also
   explains why nothing in the loss could fix it and why BROAD (odd positions) broke by 100.
3. Caveat: per-update KL fell to 0.002 and clip to ~0 by 250 (lr 2.5e-5), so the policy barely
   moved after 150 — stable partly because it was nearly frozen. Night 4 separates the two: NOBN
   without rehearsal (does forgetting return? does the break?) and NOBN with rehearsal at a flat
   lr 1e-4 (does learning continue without breaking?). 400-game ladder for REHEARSE_NOBN running.
Prediction check: Claude's prediction (holds past 250 with flat grad norm if BN is the mechanism)
— correct.

**400-game ladder, REHEARSE_NOBN (600):** +34 =12 -154 at 1320, +34 =12 -154 at 1400, fit **1116
(1072-1155)** — vs prior 965 (906-1015), DECAY 998 (942-1045), REHEARSE_D 1047 (996-1094). The
intervals no longer overlap the prior's: RL has added ~150 points on the outside measure, with the
human knowledge intact. Night 4 (NOBN_PLAIN, REHEARSE_NOBN_F) running.

## Night 4: NOBN_PLAIN (frozen BN, no rehearsal, lr decay) and REHEARSE_NOBN_F (frozen BN, rehearsal 0.5, flat lr 1e-4) — 600 updates each, no alarm

| arm | update | human_top1 | human_kl | prior_score | entropy | per-update KL | clip | grad norm |
|---|---|---|---|---|---|---|---|---|
| NOBN_PLAIN | 50 | 0.422 | 0.35 | 0.57 | 0.37 | 0.012 | 0.07 | 0.87 |
| | 150 | 0.413 | 0.51 | 0.69 | 0.32 | 0.007 | 0.04 | 1.13 |
| | 300 | 0.405 | 0.58 | 0.68 | 0.29 | 0.003 | 0.02 | 1.02 |
| | 600 | 0.410 | 0.62 | 0.71 | 0.26 | 0.003 | 0.02 | 1.15 |
| REHEARSE_NOBN_F | 50 | 0.466 | 0.08 | 0.62 | 0.48 | 0.009 | 0.05 | 0.90 |
| | 150 | 0.472 | 0.09 | 0.62 | 0.47 | 0.008 | 0.06 | 0.94 |
| | 300 | 0.471 | 0.12 | 0.75 | 0.47 | 0.010 | 0.06 | 0.89 |
| | 450 | 0.472 | 0.13 | 0.76 | 0.46 | 0.008 | 0.07 | 0.91 |
| | 600 | 0.476 | 0.14 | **0.83** | 0.46 | 0.009 | 0.08 | 0.92 |

Evals: NOBN_PLAIN own mate-in-1 0.63, finishes 0.57/0.34/0.25, ladder (40) +10 =4 -26, fit 1137
(1070-1208). REHEARSE_NOBN_F mate-in-1 0.44, finishes 0.53/0.39/0.24, ladder (40) +12 =3 -25, fit
1146 (1072-1217). Matrix (200 games, seed 20): REHEARSE_NOBN_F 0.580 (vs prior 0.70), REHEARSE_NOBN
0.570 (0.72), NOBN_PLAIN 0.568 (0.73), prior 0.282; the three NOBN arms are within noise of one
another (0.46-0.54).

Reading:
1. **Freezing the BatchNorm statistics alone stops the break.** NOBN_PLAIN has no rehearsal, no
   anchor, and ran 600 updates with a flat gradient norm and prior_score 0.57 -> 0.71. Every
   collapse in this project since the refresh was introduced (2026-09-16) had the same amplifier.
2. **Rehearsal is what protects the human knowledge, not what gives strength.** Without it
   human_top1 sinks to 0.41 and stays there (entropy 0.26); with it 0.47-0.48 (entropy 0.46-0.48).
   Head to head and on the 40-game ladder the two are within noise. The value of rehearsal is that
   the network stays broad: entropy holds, and the run keeps learning.
3. **At the flat learning rate the run keeps improving without breaking**: per-update KL steady at
   0.006-0.010, clip 0.05-0.08 (the healthy band), prior_score climbing to 0.83 at 600 while
   human_top1 is 0.476. This is the recipe: `bn_refresh false`, `rehearsal_coef 0.5`, lr 1e-4 flat,
   the guards on. Runs longer than 600 are now meaningful; LONG_NOBN (+900 from REHEARSE_NOBN_F)
   launched 03:10, 400-game ladders for REHEARSE_NOBN_F and NOBN_PLAIN running.
Prediction check: Claude predicted "if BN is the mechanism, NOBN holds" — held in all three arms.

**400-game ladders (night 4 arms):** REHEARSE_NOBN_F 1128 (1089-1166); NOBN_PLAIN 1130
(1088-1164); REHEARSE_NOBN 1116 (1072-1155); prior 965 (906-1015). The three frozen-BN arms are
indistinguishable on the outside measure (~+160 over the prior); rehearsal's contribution is the
retained human knowledge and entropy, not extra strength at 600 updates. LONG_NOBN (+900) running:
at its update 300 (900 total) prior_score 0.71-0.79, human_top1 0.467.

## LONG_NOBN: +900 updates from REHEARSE_NOBN_F (frozen BN, rehearsal 0.5, flat lr 1e-4, guards on) — 1,500 updates total, no alarm

Driver `run_long_nobn.sh`, 03:06-10:24 (7.0 h training, 25,370 s). Optimizer state restored.

| update (of 900) | human_top1 | human_kl | prior_score | entropy | reh_ce | per-update KL | grad norm |
|---|---|---|---|---|---|---|---|
| 50 | 0.474 | 0.154 | 0.81 | 0.44 | 1.431 | 0.009 | 0.87 |
| 300 | 0.467 | 0.174 | 0.71 | 0.44 | 1.391 | 0.008 | 0.99 |
| 600 | 0.466 | 0.197 | 0.75 | 0.43 | 1.352 | 0.009 | 0.93 |
| 900 | 0.462 | 0.219 | 0.81 | 0.42 | 1.310 | 0.011 | 0.88 |

prior_score wandered 0.69-0.86 across the 18 checks (40-game alarm matches, ±0.15 noise band).
Evals: own-game decisive 0.75, mate-in-1 0.43, finishes 0.54/0.36/0.26. **400-game ladder: +47 =13
-140 at 1320, +41 =14 -145 at 1400, fit 1170 (1130-1202)** — `LONG_NOBN/elo.json`. Matrix (200
games, seed 21): vs prior 0.80, vs REHEARSE_NOBN_F 0.55; REHEARSE_NOBN_F vs prior 0.80.

Reading:
1. **The recipe holds for 1,500 updates.** Grad norm 0.86-1.00 throughout, entropy 0.44 -> 0.42,
   per-update KL 0.006-0.013 (the healthy band). No alarm. This is the first run in the project
   that trained past 600 without a collapse, and it did so at the flat learning rate.
2. **Strength keeps growing, slowly.** Ladder 1128 (1089-1166) -> 1170 (1130-1202): about +40 for
   900 updates, intervals overlapping at the edge, so the gain is likely but not proven by this pair
   alone. Head to head 0.55 vs its parent (noise band ±0.05 on 200 games) says the same: better,
   but not by much. Against the prior it is 0.80 (REHEARSE_NOBN_F also 0.80), so the internal
   matrix has saturated as a dial — use the ladder.
3. **Rehearsal held the human knowledge but did not freeze it.** human_top1 0.476 -> 0.462 over 900
   updates (prior 0.481), while human_kl rose 0.14 -> 0.22 and the rehearsal CE fell 1.43 -> 1.31.
   The policy is moving away from the prior's distribution (higher KL) while still ranking the
   human move first almost as often — it is sharpening on the human positions, not forgetting them.
   Compare unanchored: 0.37 by update 300.
4. Cost: ~+40 Elo per 7 GPU-hours at this size. The next lever is unlikely to be more updates of the
   same recipe; the candidates are width (256 -> 384 or a deeper tower), more human data for the
   prior, or the reward/opponent side — to be decided with the owner.
Prediction check: no prediction was recorded before this run (Claude's or the owner's).
Best checkpoint by the outside measure: `experiments/rehearsal/LONG_NOBN` (1170, 400 games).
