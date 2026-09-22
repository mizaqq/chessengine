# Prior-anchored self-play arms (change prior-anchored-selfplay) — 2026-09-22

Question: the policy improves for 200-600 guarded PPO updates from any prior, then loses to
the prior; and LONG256X's head-to-head gain over its prior did not show on the Stockfish
ladder. Does anchoring to the prior (loss term) or aiming the pool at the opponents the learner
loses to (PFSP) hold the gains? Constraint (owner): search-free everywhere.

Arms, both from slhi2_256, 600 updates, guards as LONG256X (target_kl 0.02, alarm 0.5 / 2 on
40 games), lr 1e-4 flat, pool 5 boards:
- KLPRIOR: `prior_kl_coef 0.1`, uniform pool of 4 snapshots.
- PFSP: `opponent_pool_sampling pfsp` (power 2, floor 0.05), `opponent_pool_size 12`, coef 0
  (drift still logged as mean_prior_kl).
Read alongside DECAY and NOPOOL (experiments/width/outcome.md), same budget and prior.

Predictions (before the run):
- Owner: (not given)
- Claude: KLPRIOR never trips the alarm and lands inside the prior's ladder interval
  (932, 773-1024); PFSP trips later than LONG256X's 300 but still trips. mean_prior_kl in the
  unanchored arms grows past 0.3 nats before the alarm.

## KLPRIOR — alarm at 300, worst prior match yet (0.19)

| update | mean_prior_kl | per-update KL | clip | policy loss | kl_stop | prior_score |
|---|---|---|---|---|---|---|
| 50 | 0.25 | 0.011 | 0.07 | -0.002 | 0.2 | 0.58 |
| 100 | 0.42 | 0.012 | 0.09 | -0.002 | 0.6 | 0.73 |
| 150 | 0.59 | 0.012 | 0.08 | 0.015 | 1.0 | 0.59 |
| 200 | 0.83 | 0.021 | 0.13 | 0.024 | 1.0 | 0.53 |
| 250 | 0.99 | 0.055 | 0.19 | 0.038 | 1.0 | 0.29 |
| 300 | 1.00 | 0.059 | 0.23 | 0.049 | 1.0 | 0.19 (alarm) |

Kept weights: update 200. Evals: mate-in-1 0.55, finishes d2/d10/d20 0.51/0.28/0.21, gifts/100 mate
0.85 material 5.7. Ladder: +5 =3 -32 at 1320, fit 953 (820-1029). Matrix: pending with ZIEGLER.

Drift calibration (KL to the prior on 192 positions from the prior's own games, offline):
slhi2_256 0.00, LONG256X (kept 200) 0.56, KLPRIOR (kept 200) 0.57, NOPOOL (kept 400) 0.68,
DECAY (kept 500) 0.71. One KL-only update on LONG256X (coef 0.1, adv 0) moves it 0.56 -> 0.38,
so the term's sign and direction are right.

Reading: at coef 0.1 the anchor did not bind (same drift as unanchored at update 200), and from
update 200 it destabilised PPO: the LONG256B signature (per-update KL x5, clip x3, policy loss
positive) while every other arm held 0.012 / 0.08 throughout. Mechanism (inference, not yet
measured directly): the KL term's gradient on a move scales with log(pi/prior), which grows
with the drift; at 0.56 nats the term's gradient norm was already 2x the policy gradient's
(0.17 vs 0.08). Pull grows with distance, steps grow, drift grows. Kickstarting/AlphaStar do
not report how they kept the loss form stable. Follow-up: arm ZIEGLER puts the same quantity
into the reward (Ziegler et al. 2019), where the clipped PPO step bounds it. Owner: "try
ziegler". Claude's prediction for ZIEGLER: trust band holds (per-update KL ~0.012), drift
plateaus below 0.5 nats, alarm later than 300 or never; strength within noise of DECAY.

## PFSP — alarm at 450, trust band held, drift and entropy did the damage

| update | mean_prior_kl | per-update KL | clip | game entropy | pool_score | prior weight in pool | prior_score |
|---|---|---|---|---|---|---|---|
| 50 | 0.36 | 0.011 | 0.07 | 0.43 | 0.63 | 0.45 | 0.60 |
| 100 | 0.66 | 0.011 | 0.08 | 0.31 | 0.52 | 0.24 | 0.62 |
| 200 | 0.67 | 0.011 | 0.08 | 0.31 | 0.57 | 0.12 | 0.64 |
| 300 | 0.84 | 0.012 | 0.09 | 0.25 | 0.43 | 0.11 | 0.61 |
| 350 | 0.90 | 0.013 | 0.08 | 0.22 | 0.50 | 0.08 | 0.64 |
| 400 | 1.19 | 0.013 | 0.08 | 0.15 | 0.38 | 0.07 | 0.49 |
| 450 | 1.37 | 0.030 | 0.09 | 0.11 | 0.35 | 0.06 | 0.36 (alarm) |

Kept weights: update 350. Evals: mate-in-1 0.48, finishes d2/d10/d20 0.59/0.26/0.26, gifts/100
mate 1.00 material 6.9. Ladder: +4 =1 -35 at 1320, fit 953 (817-1036) — the prior's score.

Reading:
1. PPO itself stayed healthy to 400 (KL 0.011-0.013, clip 0.08), unlike KLPRIOR; the fall came
   with entropy (0.43 -> 0.11) and drift (0.36 -> 1.37 nats), the same shape as every unanchored
   arm, just later than LONG256X (300) and earlier than NOPOOL (500) / DECAY (600).
2. PFSP behaved as specified and not as hoped. The learner kept beating the prior in pool games,
   so f_hard pushed the prior's share from 45% to 6% and gave the games to recent snapshots it
   was losing to (pool_score 0.35-0.43 from 300). Anchoring through opponents needs the
   anchor to be an opponent the learner *loses* to; while it wins, PFSP removes the prior.
3. The win-rate estimate is stale at 6%: ~1 prior game per several updates while the 40-game
   evaluation already showed the prior_score falling (0.64 -> 0.49 -> 0.36). AlphaStar's
   league had orders of magnitude more games per estimate. A fix would be to feed the
   evaluation's prior_score into the EMA or to reserve a fixed prior share; not tried.
Prediction check: Claude said "trips later than 300 but still trips" — correct (450).

## ZIEGLER — alarm at 300; beta 0.05 did not bind either

| update | logratio/ply | mean_prior_kl | per-update KL | clip | game entropy | policy loss | prior_score |
|---|---|---|---|---|---|---|---|
| 50 | 0.34 | 0.37 | 0.011 | 0.09 | 0.40 | -0.000 | 0.53 |
| 100 | 0.56 | 0.62 | 0.013 | 0.10 | 0.30 | -0.001 | 0.70 |
| 150 | 0.66 | 0.70 | 0.014 | 0.11 | 0.27 | -0.007 | 0.59 |
| 200 | 0.79 | 0.85 | 0.015 | 0.11 | 0.24 | 0.002 | 0.53 |
| 250 | 1.01 | 1.13 | 0.023 | 0.10 | 0.17 | 0.029 | 0.41 |
| 300 | 1.14 | 1.24 | 0.049 | 0.15 | 0.17 | 0.041 | 0.39 (alarm) |

Kept weights: update 200. Evals: mate-in-1 0.52, finishes d2/d10/d20 0.57/0.34/0.37, gifts/100
mate 0.90 material 6.6. Ladder: +6 =0 -34 at 1320, fit 1005 (875-1103), second to DECAY.

Reading:
1. The reward form kept PPO healthier for longer than the loss form (KL 0.011-0.015 to 200 vs
   KLPRIOR's 0.021 at 200) but the band still broke at 250-300 and the alarm fired at 300, the
   baseline's update. Drift ran 0.37 -> 1.24 nats, the same curve as every other arm; at beta
   0.05 the penalty was ~0.05 per ply against terminal rewards of 2 and did not bend it.
2. Across KLPRIOR, PFSP, ZIEGLER, NOPOOL, DECAY and LONG256X the drift-from-prior curve is
   nearly identical in shape (0.25-0.37 at update 50, ~0.7 at 150-200, >1 by the alarm); only
   DECAY, which shrinks the step, slowed it. The gentle anchors did not bind. A binding anchor
   needs a coefficient roughly 5-10x larger, where Kickstarting's plateau is expected: that is the
   dose-response experiment still open.
3. Six-way matrix (200 games per pair, row score): NOPOOL 0.58, PFSP 0.53, LONG256X 0.53,
   DECAY 0.49, KLPRIOR 0.46, prior 0.41. Ladder fits: DECAY 1047, ZIEGLER 1005, NOPOOL 972,
   KLPRIOR 953, PFSP 953, prior 932, LONG256X 868. Every RL arm beats the prior head to head by
   0.54-0.62; on the ladder the arms sit 20-115 points above it with overlapping intervals.
   RL from this prior is worth a small, hard-to-resolve gain, whichever guard is used.
Prediction check: Claude predicted trust band holds, drift plateaus < 0.5, alarm later than 300
— wrong on all three; only "within noise of DECAY" held.

## BROAD — alarm at 100; no opening games at all made the opening collapse at once

| update | mean_prior_kl | per-update KL | clip | game entropy | pool_score | prior_score |
|---|---|---|---|---|---|---|
| 50 | 0.87 | 0.012 | 0.10 | 0.26 | 0.59 | 0.45 |
| 100 | 1.23 | 0.012 | 0.09 | 0.17 | 0.44 | 0.42 (alarm) |

No evaluation passed, so the restored weights are the prior's (ladder 932 = the prior's; own-game
mate-in-1 0.28 and finishes 0.26/0.18/0.19 are the prior's numbers on those evals).

Reading:
1. Drift at update 50 was 0.87 nats, 2-3x every other arm (0.25-0.37), and entropy was already
   0.26. All 9 game boards started at fullmove ~14-22 of 2000+ games: sharper positions, shorter
   games, more terminal rewards per update, and bigger advantages than from the opening.
2. The prior match plays from the opening. With zero opening boards the network's opening play
   was never visited and it degraded to 0.45 within 50 updates from middlegame training alone.
   This is the forgetting mechanism in its purest form: what is not played is not held, and
   generalisation from the middlegame carried the damage into the opening. The earlier arms'
   4 opening boards were what kept the prior match up for 300 updates.
3. Owner's idea was right about the mechanism and wrong about the direction of the cure at this
   dose: start diversity has to *include* the positions the evaluation and the opponents will
   pose. A future version keeps opening boards and adds human starts at varied depths (plies
   4-60), not middlegames only.
Prediction check: Claude predicted a later alarm and a held ladder — wrong; the alarm came 3x
earlier than any arm.

## Long ladder (400 games per checkpoint, 100 per colour at 1320 and 1400)

| checkpoint | 1320 | 1400 | fit (95%) |
|---|---|---|---|
| SLHI2_256 (prior) | +20 =13 -167 | +9 =5 -186 | 965 (906-1015) |
| DECAY | +24 =4 -172 | +17 =4 -179 | 998 (942-1045) |
| ZIEGLER | +16 =6 -178 | +16 =3 -181 | 957 (906-1013) |

With 10x the games, DECAY's earlier 1047 (40 games) shrank to 998 and the prior's 932 rose to 965.
DECAY is ~30 points above the prior with heavily overlapping intervals; ZIEGLER is at the prior.
Conclusion for the day: RL from the high-Elo prior, with every guard and anchor tried, adds at
most a few tens of Elo against an outside opponent, while winning 55-62% head to head against
the prior. The head-to-head margin is mostly opponent-specific (Balduzzi 2019).

Owner's idea (2026-09-22): "play more games in the learning ... have more midgames or have first
10 moves random". Arm: all 9 game boards start from high-Elo human middlegames (the arms so far
had 5 middlegame boards from the 2013 low-Elo file and 4 opening boards). No code change.
Claude's prediction: alarm later than 300, ladder at or above the prior's (the learner spends
its games where the prior is strong); collapse not removed, because the teacher is unchanged.
Owner's prediction: (not given).

## ZD — alarm at 150; beta 0.3 blew up the value scale, drift unchanged until then

| update | logratio/ply | mean_prior_kl | loss | per-update KL | clip | game entropy | prior_score |
|---|---|---|---|---|---|---|---|
| 50 | 0.30 | 0.32 | 1.16 | 0.013 | 0.10 | 0.39 | 0.59 |
| 100 | 0.66 | 0.70 | 3.06 | 0.016 | 0.13 | 0.30 | 0.49 |
| 150 | 0.91 | 1.01 | 5.65 | 0.051 | 0.23 | 0.42 | 0.21 (alarm) |

Kept weights: update 50. Evals: mate-in-1 0.43, finishes 0.51/0.31/0.29, gifts/100 mate 1.19
material 6.8. Ladder: +4 =1 -35, fit 953 (the prior's). Matrix (200 games, seed 15, row score):
ZD 0.575 (vs prior 0.64, DECAY 0.53, ZIEGLER 0.54, BROAD 0.59), DECAY 0.566, prior 0.463,
ZIEGLER 0.453, BROAD 0.443. The 50-update checkpoint is the best head-to-head result of the day.

Reading:
1. Six times the penalty did not change the drift curve at all: 0.32 / 0.70 at 50 / 100, the
   same numbers as ZIEGLER (0.37 / 0.62), KLPRIOR (0.25 / 0.42), PFSP (0.36 / 0.66), LONG256X.
   Whatever moves the policy away from the prior at ~0.35 nats per 50 updates is not the game
   reward's gradient, or the anchors would have bent it. Candidates: the BatchNorm statistics
   refresh from own-play observations every update, self-imitation replay, guided demos.
2. What beta 0.3 did do: at ~0.9 nats/ply x 40 own plies the penalty is ~10 per game against a
   win of 2, the value targets grew with it (loss 1.2 -> 5.7, value head chasing them), the
   advantages grew, the clipped step no longer bounded the move (KL 0.051, clip 0.23) and PPO
   destabilised by 150. A reward-form anchor at binding strength needs advantage/reward
   normalisation (Ziegler normalise their rewards; Andrychowicz's "no effect" was at fixed scale).
3. Both anchor forms, at both doses, made the fall earlier, never later. Only step-size
   reduction (DECAY) and fewer sharp opponents (NOPOOL) delayed it.
Prediction check: Claude predicted drift plateau, no alarm, ~0.5-0.55 vs prior — wrong on all
three; the 50-update weights beating the prior 0.64 was not predicted either.

Binding anchor: `prior_kl_beta 0.3` (6x ZIEGLER) + DECAY's lr schedule. Claude's prediction:
drift plateaus at 0.3-0.5 nats/ply and the alarm does not fire by 600; head-to-head vs the prior
stays near 0.5-0.55 (the Kickstarting plateau); ladder at the prior's level or slightly above.
Owner's prediction: (not given).

## Long ladder — (pending; `experiments/elo/run_ladder_long.sh`, 400 games at 1320/1400)

## Drift probes (2026-09-22 evening): what moves the policy off the prior?

Every 600-update arm drifted at the same rate whatever the anchor (~0.3 nats at update 50, ~0.7
at 100-150). Offline: one BatchNorm-statistics refresh on own play moves the prior copy by 0.001
nats (5 refreshes 0.004) — not the BN refresh. 100-update arms, recipe as LONG256X, `mean_prior_kl`
(on the learner's own positions) and `prior_score` at 50 / 100:

| arm | change | drift 50 | drift 100 | prior_score 50 / 100 |
|---|---|---|---|---|
| BASE100 | none | 0.36 | 0.49 | 0.63 / 0.69 |
| NOSIL100 | sil_updates 0 | 0.39 | 0.55 | 0.57 / 0.53 |
| NOGUIDE100 | guide_epsilon 0 | 0.33 | 0.54 | 0.66 / 0.57 |

Self-imitation and the guided demos are not the driver (drift unchanged within noise). Probe 2:

| arm | change | drift 50 | drift 100 | per-update KL | prior_score 50 / 100 |
|---|---|---|---|---|---|
| VC01 | value_coef 0.1 | 0.37 | 0.52 | 0.011 | 0.53 / 0.61 |
| ENT0 | entropy_coef 0 | 0.39 | 0.62 | 0.008-0.012 | 0.58 / 0.61 |
| LR5 | lr 5e-5 | 0.32 | 0.58 | 0.006-0.007 | 0.68 / 0.61 |

Also negative. Halving the learning rate halved the per-update KL (0.006 vs 0.012) and left the
100-update drift unchanged, so `mean_prior_kl` on the learner's own positions is not a measure of
weight movement: the learner's trajectory is exactly the set of positions where it deviated from
the prior, and after a deviation the game is off the prior's distribution, where the prior is
flat and any sharpened policy shows a large KL. On-policy drift is a selection effect as much as
a weight effect. Next: drift on a FIXED set of human positions (SL eval set) plus human-move
top-1 per checkpoint — `experiments/anchor/fixed_drift.json`.

## Fixed-set drift (2026-09-22 evening): forgetting measured in the prior's own domain

6,000 held-out human positions (human_hi2_eval, both players >= 2000). Exact KL(ckpt || prior)
and top-1 agreement with the human move (`experiments/anchor/fixed_drift.json`):

| checkpoint | updates kept | KL to prior | human top-1 |
|---|---|---|---|
| slhi2_256 (prior) | 0 | 0.000 | 0.481 |
| ZD | 50 | 0.298 | 0.431 |
| BASE100 | 100 | 0.362 | 0.425 |
| VC01 | 100 | 0.416 | 0.422 |
| LR5 | 100 | 0.528 | 0.421 |
| NOSIL100 | 100 | 0.602 | 0.404 |
| ENT0 | 100 | 0.654 | 0.400 |
| LONG256X | 200 | 0.733 | 0.380 |
| KLPRIOR (loss anchor) | 200 | 0.865 | 0.375 |
| ZIEGLER (reward anchor) | 200 | 0.986 | 0.355 |
| PFSP | 350 | 0.918 | 0.368 |
| NOPOOL | 400 | 0.844 | 0.374 |
| DECAY | 500 | 0.901 | 0.376 |

Reading:
1. Forgetting is real, fast and monotone in updates: human-move accuracy 0.481 -> 0.431 after 50
   updates, ~0.42 at 100, ~0.38 at 200, ~0.37 by 350-500. Fifty PPO updates erase twice what the
   second month of data added (0.447 -> 0.471). The saturation near 0.37 matches the plateau of
   every alarm: once the human knowledge is gone the learner only has what self-play taught it.
2. Neither anchor protected the human domain: at 200 kept updates KLPRIOR (0.865) and ZIEGLER
   (0.986) drifted further than the unanchored LONG256X (0.733) and lost as much or more top-1.
   Both anchors measured the KL on the learner's *own* positions; nothing pulled on the positions
   the prior was trained on. Anchoring on-policy does not protect off-policy knowledge.
3. The 100-update arms span 0.36-0.65 KL for the same update count: single-arm drift comparisons
   at this budget are noise. Top-1 is tighter (0.40-0.425) and is the better forgetting dial.
4. The remedy this points to is rehearsal in the prior's domain: mix the supervised human-move
   loss on human positions into every RL update (InstructGPT's PPO-ptx: pretraining gradients
   mixed into PPO to remove the "alignment tax"; continual-learning experience replay). This is
   the one anchor that acts where the forgetting happens. Not yet run.
