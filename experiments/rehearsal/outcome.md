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

## Night 2: REHEARSE_V01, REHEARSE_ENT0 — pending (`run_night2.sh`)
Claude's prediction: if the value loss is the growing term, REHEARSE_V01 keeps grad norm ~1.0 past
200 and human_top1 >= 0.44 at 300+; REHEARSE_ENT0 breaks like the others. If both break, the next
suspect is the interaction of the rehearsal CE with PPO's clipped surrogate itself.
Claude's prediction: REHEARSE_D keeps human_top1 >= 0.44 and prior_score >= 0.5 to 600 (no alarm),
ladder >= DECAY; REHEARSE_C1 keeps human_top1 >= 0.46 but prior_score sits nearer 0.5-0.6 (less RL
gain). If both still destabilise after 150, the step size is not the cause and the next suspect is
the combined objective itself (value loss on the shared trunk past 100 updates; PPG-style split).
Owner's prediction: (not given).
