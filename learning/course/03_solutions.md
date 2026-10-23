# Solutions: self-play

Each block replaces the TASK cell of the same name.

## read_matrix

```python
BEST_ROW_M1 = "SL"
RL_VS_RL_MEAN = 0.5
DRIFT_SENTENCE = """The RL checkpoints are at par with each other and all lose to the prior: self-play optimised beating the current self, and the current self had drifted below the prior."""
```

## pool_members

```python
MEMBERS_AT_120 = 3                      # prior, snap_50, snap_100
PRIOR_PROB_AT_120 = 1 / 3
MEMBERS_AT_300 = 5                      # prior + the last four snapshots
PRIOR_PROB_AT_300 = 1 / 5
SNAPS_AT_300 = ["snap_150", "snap_200", "snap_250", "snap_300"]
```

## read_pool

```python
REACHED_PAR = False
RL_ORDER_AFTER_POOL = "ordered"
```

## exploiter

```python
MY_PEAK = 0.62
MY_SCORE_RESETS = 0
MY_READING = "learner_robust_to_ppo_exploiter"
MY_WHY_COPY = "prior_too_weak_to_reach_070"
```

## mmd

```python
MY_KL = 0.8 * math.log(1.6) + 0.2 * math.log(0.4)       # 0.193
MY_ADDED = 0.05 * MY_KL                                  # 0.0096
MY_MAGNET_AFTER = 0.98 * 1.0 + 0.02 * 2.0                # 1.02
MY_MMD64_GAIN = (1439 + 1455 + 1423 + 1470) / 4 - (1391 + 1414) / 2   # 44.25
MY_MMD128_VS_B128 = (1444 + 1399) / 2 - (1451 + 1481) / 2             # -44.5
MY_WHY = "same_job"
MY_LESS_EXPLOITABLE = False
```
