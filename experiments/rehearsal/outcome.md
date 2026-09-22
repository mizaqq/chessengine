# Rehearsal arms (change rehearsal-ppo) — 2026-09-22 evening

Question: does mixing the supervised human-move loss into every PPO step (InstructGPT PPO-ptx)
stop the forgetting that every anchor missed (human top-1 0.481 -> 0.43 after 50 updates, 0.37 by
the alarm; experiments/anchor/fixed_drift.json)?

## REHEARSE — (pending; driver `run_rehearse.sh`)
Recipe: LONG256X's, plus `rehearsal_coef 0.5`, 256 human positions per minibatch step from a 400k
subset of the training split; `human_top1` / `human_kl_prior` on 6,000 fixed eval positions.
Owner's prediction: (not given).
Claude's prediction: alarm later than 450 or never; human_top1 >= 0.46 at 600; mean_rehearsal_ce
near 1.9 throughout; ladder at or above DECAY (998 on 400 games). Failure mode to watch: prior_score
pinned at ~0.5 with human_top1 ~0.48 = the rehearsal term dominates and RL adds nothing.
