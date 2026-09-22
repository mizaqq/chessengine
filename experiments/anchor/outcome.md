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

## PFSP — (pending)

## ZIEGLER — (pending; driver `run_ziegler.sh`, after the anchor arms)
