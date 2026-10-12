# Workshop 8 solutions
Only after a check failed twice. One block per task, in notebook order.

## noise

```python
def se(p, n):
    return math.sqrt(p * (1 - p) / n)
MY_SPREAD = 0.5325 - 0.45                 # 0.0825
MY_SPREAD_IS_NOISE = True                 # 4 SE of one 200-game match is 0.141
def pooled(matches):
    return sum(s * n for s, n in matches) / sum(n for _, n in matches)
MY_L95_POOLED = (0.55 * 200 + 0.54 * 400 + 0.50 * 200) / 800     # 0.5325
MY_L95_Z = (0.5325 - 0.5) / se(0.5, 800)                          # 1.84
```

## lambda

```python
V = [0.4, 0.6]
MY_A_LAM1 = [0.99**2 * 2 - 0.4, 0.99 * 2 - 0.6]                                  # 1.560, 1.380
MY_A_LAM095 = [0.99 * 0.6 - 0.4 + 0.99 * 0.95 * (0.99 * 2 - 0.6), 0.99 * 2 - 0.6]  # 1.492, 1.380
MY_EV_PLAIN4 = 0.610
MY_EV_L95 = 0.716
MY_EV_MEANS_BETTER = False       # the lambda-0.95 target contains V's own guesses
```

## rehearsal

```python
MY_HALF_DOSE_MATTERS = False     # 0.467 vs 0.468
MY_R05L_VS_R0 = 0.481
MY_WITHIN_NOISE = True           # 2 SE of 400 games is 0.05
MY_READING = "brake"
```

## batch

```python
MY_PURE_NOISE_FACTOR = 0.5       # 1 / sqrt(4)
MY_MEASURED_FACTOR = 0.429 / 0.858
MY_MOSTLY = "noise"
MY_B64_POOLED = (0.5175 * 400 + 0.575 * 400) / 800   # 0.546
```

## vtrace

```python
# ply 2: delta = 0.99 * 2 - 0.1 = 1.88; rho = 0.25; d = 0.25 * 1.88 = 0.47
MY_TARGET_2 = 0.1 + 0.47                  # 0.57
MY_ADV_2 = 1.88                           # rho weights the loss, not the advantage
# ply 0: delta = 0.99 * 0.1 - 0.2 = -0.101; rho = 1, c = 0.95; d = -0.101 + 0.99 * 0.95 * 0.47 = 0.341
MY_TARGET_0 = 0.2 + 0.341                 # 0.541
MY_TARGET_0_FRESH = 0.2 + (-0.101 + 0.99 * 0.95 * 1.88)   # 1.867
```

## diagnose

```python
MY_DATA_WAS_STALE = False                 # rho mean 0.93
MY_STEPS_USED = 7.7
MY_WHY_STOP = "kl_guard"                  # it fired in every update
MY_FAILURE = "refit_same_games"
MY_B64_SOURCE = "more_independent_games"
```
