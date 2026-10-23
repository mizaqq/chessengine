# Solutions: optimisation at scale

Each block replaces the TASK cell of the same name.

## batch

```python
MY_PURE_NOISE_FACTOR = 0.5       # 1 / sqrt(4)
MY_MEASURED_FACTOR = 0.429 / 0.858
MY_MOSTLY = "noise"
MY_B64_POOLED = (0.5175 * 400 + 0.575 * 400) / 800   # 0.546
```

## batch128

```python
MY_PURE_NOISE = 2 ** -0.5                   # 0.707
MY_MEASURED = 0.343 / 0.429                 # 0.80
MY_STILL_MOSTLY_NOISE = False               # 0.80 is 0.09 above 0.71
MY_LADDER_GAP = (1451 + 1481) / 2 - (1391 + 1414) / 2     # 63.5
MY_H2H = (match("experiments/batch/matrix_B128.json", "B128", "B64L")[0]
          + match("experiments/batch/matrix_B128_confirm.json", "B128", "B64L")[0]) / 2   # about 0.51
MY_VERDICT_FROM = "ladder"
```

## pbt

```python
# TASK: pbt
MY_ROUND1 = None                 # gap 0.475 - 0.44 = 0.035 < 0.05: nobody copies
MY_ROUND2 = (0, 1)               # gap 0.5425 - 0.425 = 0.1175: member 0 copies member 1
MY_LR_CHOICES = [0.8e-4, 1.2e-4]
MY_LR_ROUND1 = 1.2e-4
MY_LR_ROUND12 = 5.1e-5
MY_SE_DIFF = 0.05                # sqrt(2) * 0.035: the guard is one standard error of a difference
MY_LR_LESSON = "noisy_only"
```
