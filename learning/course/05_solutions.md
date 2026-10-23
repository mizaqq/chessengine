# Solutions: off-policy and offline RL

Each block replaces the TASK cell of the same name.

## sil_terms

```python
def sil_terms(logp, ret, value):
    adv = max(ret - value, 0.0)
    return -logp * adv, 0.5 * adv ** 2

MY_POLICY_TERMS = [-math.log(0.2) * 1.5, 0.0, 0.0]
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

## awr

```python
MY_RAW = [math.exp(0.2), math.exp(-0.8)]          # 1.221, 0.449
_m = (MY_RAW[0] + MY_RAW[1]) / 2
MY_W = [MY_RAW[0] / _m, MY_RAW[1] / _m]           # 1.462, 0.538 (nothing reaches 20)
MY_EFFECTIVE = sum(MY_W) ** 2 / (2 * sum(w * w for w in MY_W))   # 0.824
MY_BETA_INF = "bc"                                # every weight -> exp(0) = 1
MY_BETA_ZERO = "copy_only_the_best"               # the largest z - V takes all the weight
MY_NORMALISE_FAIR = True
MY_SHARPER_HELPS = False                          # AWR05 0.50 vs BC1, AWR1 0.55
MY_BC1_GAIN = "low_lr_epoch"
```

## iql

```python
# tau (1 - V) = (1 - tau)(V + 1)  ->  V = 2 tau - 1
MY_V_TAU = {0.5: 0.0, 0.7: 0.4, 0.9: 0.8}
MY_Q_TARGET = 0.99 * -0.5                         # -0.495
MY_SIGN = "opponent_to_move"                      # V(s') is the opponent's value; good for them is bad for the mover
MY_GIFT_WEIGHT = math.exp(3 * -0.0273)            # 0.921
MY_ENOUGH = False
```
