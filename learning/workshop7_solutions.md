# Workshop 7 solutions
Only after a check failed twice. One block per task, in notebook order.

## probe

```python
def auc_by_pairs(yes_scores, no_scores):
    """Share of (yes, no) pairs where the yes score is higher; ties count half."""
    pairs = [(y > n) + 0.5 * (y == n) for y in yes_scores for n in no_scores]
    return sum(pairs) / len(pairs)
MY_C_CONTROL600 = 0.991
MY_C_RANDOM = 0.838
MY_RL_EFFECT = "unchanged"
MY_SEE_PROBLEM = "no"
```

## favourite

```python
def push_down(s):
    return s["uniform_gift_share"] / s["gift_mass"]
MY_ARGMAX_SHARE = 0.628
MY_GREEDY_HELPS = "no"
```

## trace

```python
V = [0.2, 0.1, -0.5]
G = 0.99
MY_A_LOST = [G**3 * -2 - 0.2, G**2 * -2 - 0.1, G * -2 + 0.5]      # -2.141, -2.060, -1.480
MY_A_WON = [G**3 * 2 - 0.2, G**2 * 2 - 0.1, G * 2 + 0.5]          #  1.741,  1.860,  2.480
MY_A_LAM0 = [G * 0.1 - 0.2, G * -0.5 - 0.1, G * -2 + 0.5]         # -0.101, -0.595, -1.480
MY_GIFT_REWARDED = True
```

## leak

```python
P_E5 = 0.02
MY_RATIO = math.exp(math.log(P_E5) - 0.0)          # = 0.02
MY_KL_TERM = 0.0 - math.log(P_E5)                   # = 3.91 nats
MY_GUARD_STOPS = 0.05 * MY_KL_TERM > 1.5 * 0.02     # 0.196 > 0.03 -> True
MY_TEST_LINE = "mask_and"
```

## exploiter

```python
MY_PEAK = 0.62
MY_SCORE_RESETS = 0
MY_READING = "learner_robust_to_ppo_exploiter"
MY_WHY_COPY = "prior_too_weak_to_reach_070"
```

## calibration

```python
def gift_effect(cal):
    return sum(b["gift_score"] - b["safe_score"] for b in cal["matched"]) / len(cal["matched"])
MY_EXPLANATION = "b"
MY_GAP_REASON = "opponent_blind"
```

## hlgauss

```python
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
edges = [-1, -1/3, 1/3, 1]
cdf = [Phi((e - 0.2) / 0.5) for e in edges]
MY_RAW = [cdf[1] - cdf[0], cdf[2] - cdf[1], cdf[3] - cdf[2]]       # 0.135, 0.462, 0.340
MY_TARGET = [x / sum(MY_RAW) for x in MY_RAW]                      # 0.144, 0.493, 0.363
MY_MEAN = sum(p * c for p, c in zip(MY_TARGET, [-2/3, 0, 2/3]))    # 0.146
MY_BETA0 = "policy_drifts"
```

## reflection (section 8, discussed together, no check)

1. The learner's training opponents (prior, snapshots, itself) take a hanging piece but cannot convert it, so the game result, the only reward, barely changes; Stockfish converts it.
2. Each tried to make the learner learn the cost of a gift through a different channel (a harder opponent or a better value estimate), and each was limited by the same thing: on most boards a gift does not change the outcome, and the outcome is all PPO sees.
3. More updates of the same recipe on the stronger four-month prior; every lever tested on top of it was null.
