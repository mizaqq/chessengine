# 0018 — The collapse was not in the loss: BatchNorm statistics refreshed from narrowing rollouts

Date: 2026-09-22/23. Change: rehearsal-ppo (bn_refresh). Type: diagnose from symptoms.

## What was observed

From 2026-09-16 every guarded PPO run from any prior improved for 150-600 updates, then lost to
the prior once game entropy fell to ~0.35. Nothing in the loss changed it: KL anchors (two forms,
three doses), PFSP opponent sampling, lr decay, no pool, no self-imitation, no guidance, value
coef 0.1, entropy 0, rehearsal — all broke, always with the same signature from update ~150: the
pre-clip gradient norm growing 1 -> 4, a supervised loss RISING on the very data being fitted,
game entropy rising, then the prior match falling off a cliff.

## The mechanism

`refresh_norm_stats` recomputed every BatchNorm layer's running mean/variance from each rollout's
1,024 observations (introduced 2026-09-16 so the PPO ratio is exactly 1 before the first step).
While the games are diverse that estimate is fine. Once the policy sharpens, the rollout is a few
repeated lines and long draws: 1,024 highly correlated positions, a poor estimate of the input
distribution. Every layer is then mis-normalised for every input — human positions included — so
the loss rises everywhere, the gradient grows, the policy flattens, the games change again and the
next estimate is worse. A feedback loop through a non-parametric part of the network that no loss
coefficient can touch.

## Why it was hard to find

An offline probe (refresh the prior's statistics from its own rollouts, even near-greedy ones,
without training) moved it by only 0.001-0.034 nats: the refresh alone is harmless. The damage
needs the loop with gradient steps. Every 100-update probe was too short: the break starts at
~150. Only the in-training test settled it: with `bn_refresh false`, NOBN_PLAIN (no rehearsal),
REHEARSE_NOBN and REHEARSE_NOBN_F ran 600 updates with flat gradient norm and no alarm; at a flat
lr 1e-4 the last kept learning (prior match 0.62 -> 0.83) with human top-1 intact (0.476). The
400-game ladder: 1116 (1072-1155) vs the prior's 965 (906-1015) — the project's first RL gain
that clears the noise.

## Lessons

- A loss that rises on the data it is being fitted to is an optimizer/normalisation tell, not a
  forgetting tell.
- Eliminate loss terms one at a time, but list the non-loss parts of the update too (normalisation
  statistics, optimizer state, data pipeline) before concluding "the objective is wrong".
- Offline probes cannot see feedback loops; design the decisive in-training ablation to isolate
  one mechanism (NOBN_PLAIN) and a second to test the recipe (REHEARSE_NOBN_F).
- BatchNorm and RL mix badly: the input distribution is non-stationary and self-selected. Frozen
  statistics from the supervised phase are the safe default; LayerNorm/GroupNorm avoid the issue.

Owner's check (to be answered): why did refreshing the statistics offline do almost nothing while
the same refresh inside training broke every run?
