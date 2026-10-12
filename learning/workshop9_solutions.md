# Workshop 9 solutions
Only after a check failed twice. One block per task, in notebook order.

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

## rnd

```python
MY_BONUSES = [0.02, 0.005, 0.0]                   # the game-ending move gets no bonus
MY_WHY_FALL = "predictor_learned_visited"
MY_NOISY_TV = "target_fixed_and_deterministic"
MY_BONUS_SHARE = 0.034 / 2                        # about 0.017
MY_VERDICT = "no_gain"
```
