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

## ZIEGLER — (pending; driver `run_ziegler.sh`, after the anchor arms)

## BROAD — (pending; driver `run_broad.sh`, after ZIEGLER)

Owner's idea (2026-09-22): "play more games in the learning ... have more midgames or have first
10 moves random". Arm: all 9 game boards start from high-Elo human middlegames (the arms so far
had 5 middlegame boards from the 2013 low-Elo file and 4 opening boards). No code change.
Claude's prediction: alarm later than 300, ladder at or above the prior's (the learner spends
its games where the prior is strong); collapse not removed, because the teacher is unchanged.
Owner's prediction: (not given).
