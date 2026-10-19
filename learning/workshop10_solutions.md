# Workshop 10 solutions
Only after a check failed twice. One block per task, in notebook order.

## batch

```python
MY_PURE_NOISE = 2 ** -0.5                   # 0.707
MY_MEASURED = 0.343 / 0.429                 # 0.80
MY_STILL_MOSTLY_NOISE = False               # 0.80 is 0.09 above 0.71
MY_LADDER_GAP = (1451 + 1481) / 2 - (1391 + 1414) / 2     # 63.5
MY_H2H = (match("experiments/batch/matrix_B128.json", "B128", "B64L")[0]
          + match("experiments/batch/matrix_B128_confirm.json", "B128", "B64L")[0]) / 2   # about 0.51
MY_VERDICT_FROM = "ladder"
```

## reply

```python
MY_TARGET_PLY0 = 11        # the opponent's move at ply 1
MY_TARGET_PLY2 = 13        # the game does not end at ply 2 and ply 3 exists; ply 3's move ends the game
MY_FRESH_LOSS = 0.15 * math.log(20)        # 0.449
MY_WHY_NARROW = "self_prediction"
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

## ruler

```python
MY_DIFF = a[0] - b[0]                                    # 0.546 - 0.455 = 0.091
MY_SE_DIFF = math.sqrt(2) * math.sqrt(0.25 / 400)        # 0.0354
MY_Z = MY_DIFF / MY_SE_DIFF                              # 2.58
MY_INDEPENDENT_GAMES = False
```
