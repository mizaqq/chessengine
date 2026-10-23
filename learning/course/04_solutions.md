# Solutions: learning from human data

Each block replaces the TASK cell of the same name.

## read_pretraining

```python
PRETRAINED_LETTER = [k for k, v in HIDDEN2.items() if v == "from pretrained"][0]
FLAT_START_LETTER = [k for k, v in HIDDEN2.items() if v == "fresh"][0]
WHY_NO_PLATEAU = """The pretrained policy already puts mass on forcing moves, so the two-step reward is found often enough from the start to learn from."""
AGREEMENT_DROP = """A cost worth watching: the outcome reward narrows the policy toward its own preferences and away from the diverse human beam."""
```

## forgetting_speed

```python
_prior_top1 = FIXED["slhi2_256 (prior)"]["top1"]
MY_POINTS_LOST_AT_50 = round(100 * (_prior_top1 - FIXED["ZD"]["top1"]))     # 5
MY_MONTH2_GAIN_POINTS = 100 * (0.471 - 0.447)                                # 2.4
MY_FORGET_TO_GAIN_RATIO = MY_POINTS_LOST_AT_50 / MY_MONTH2_GAIN_POINTS
def plateau(fixed, min_kept=200):
    vals = [v["top1"] for v in fixed.values() if v["kept"] >= min_kept]
    return sum(vals) / len(vals)
MY_MEASURED_ON = "fixed"
```

## rehearsal

```python
def rehearsal_term(coef, p_human_move):
    return coef * -math.log(p_human_move)
MY_TERM = rehearsal_term(0.5, 0.2)                     # 0.805
_rd, _ = load_run("REHEARSE_D")
MY_REHEARSE_D_TOP1_100 = at(_rd, 100, "human_top1")   # 0.457
MY_BASE100_TOP1_100 = FIXED["BASE100"]["top1"]         # 0.425
MY_GAP_POINTS = round(100 * (MY_REHEARSE_D_TOP1_100 - MY_BASE100_TOP1_100))
MY_OUYANG_WINNER = "pretraining_mix"
MY_SAME_DIRECTION = True
```

## rehearsal_brake

```python
MY_HALF_DOSE_MATTERS = False     # 0.467 vs 0.468
MY_R05L_VS_R0 = 0.481
MY_WITHIN_NOISE = True           # 2 SE of 400 games is 0.05
MY_READING = "brake"
```
