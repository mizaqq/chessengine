# Workshop 4 solutions
Only after a check failed twice. One block per task, in notebook order.

## transitivity

```python
MY_H2H = _w[("LONG256X", "SLHI2_256")]          # (92, 62)
def elo_from_score(score):
    return 400 * math.log10(score / (1 - score))
MY_H2H_SCORE = _d["table"]["LONG256X"]["SLHI2_256"]   # 0.575
MY_LADDER_LEADER = "SLHI2_256"
MY_NONTRANSFERRING_PART = "non-transitive"
```

## ladder_fit

```python
def expected(elo_opp, rating):
    return 1.0 / (1.0 + 10 ** ((elo_opp - rating) / 400.0))

def loglik(rating, per_level):
    total = 0.0
    for e, c in per_level.items():
        p = expected(int(e), rating)
        total += c["win"] * math.log(p) + c["loss"] * math.log(1 - p) + c["draw"] * 0.5 * (math.log(p) + math.log(1 - p))
    return total

def my_fit(per_level, lo=400, hi=3400):
    return max(range(lo, hi + 1), key=lambda r: loglik(r, per_level))

MY_SE_RULE = "1/sqrt(n)"
MY_PREDICTED_SHRINK = math.sqrt(400 / 80)
```

## drift_dial

```python
MY_PER_UPDATE_KL_RATIO = at(_l, 100, "mean_approx_kl") / at(_b, 100, "mean_approx_kl")
MY_ONPOLICY_DRIFT_RATIO = at(_l, 100, "mean_prior_kl") / at(_b, 100, "mean_prior_kl")
MY_ONPOLICY_DRIFT_TRACKS_STEP = False
def rank_by_top1(fixed):
    return sorted(fixed, key=lambda n: fixed[n]["top1"], reverse=True)
MY_BEST_FORGETTING_DIAL = "fixed_top1"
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

## kl_anchors

```python
def kl(p, q):
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)
P_LEARNER, P_PRIOR = [0.7, 0.2, 0.1], [0.2, 0.7, 0.1]
MY_LOSS_TERM = 0.1 * kl(P_LEARNER, P_PRIOR)                    # 0.0626
def ziegler_penalty(beta, p_taken, prior_taken):
    return -beta * math.log(p_taken / prior_taken)
MY_REWARD_TERM = ziegler_penalty(0.05, 0.7, 0.2)               # -0.0626
MY_LOSS_GRADIENT_GROWS_WITH = "drift"
_zd, _ = load_run("ZD")
MY_ZD_VALUE_LOSS_GROWTH = at(_zd, 150, "mean_value_loss") / at(_zd, 50, "mean_value_loss")
MY_ZD_PENALTY_PER_GAME = 0.3 * at(_zd, 150, "mean_prior_logratio") * 40
```

## pfsp

```python
def pfsp_probs(win_rates, power=2, min_weight=0.05):
    raw = {n: (1.0 - w) ** power + min_weight for n, w in win_rates.items()}
    total = sum(raw.values())
    return {n: v / total for n, v in raw.items()}
MY_SPEC = pfsp_probs({"prior": 0.3, "snap_a": 0.5, "snap_b": 1.0})
def ema(old, score, weight=0.1):
    return (1 - weight) * old + weight * score
MY_AFTER_LOSS = ema(0.5, 0.0)          # 0.45
_pf, _ = load_run("PFSP")
MY_PRIOR_SHARE_AT_ALARM = at(_pf, 450, "pool_weight_prior")
MY_WHY_SHARE_FELL = "learner_kept_winning"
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

## alphastar

```python
ABLATION = {"no_human_data": 149, "supervised_frozen": 936, "human_init": 1020, "plus_supervised_kl": 1400, "plus_statistics_z": 1540}
MY_KL_GAIN = ABLATION["plus_supervised_kl"] - ABLATION["human_init"]      # 380
MY_Z_GAIN = ABLATION["plus_statistics_z"] - ABLATION["plus_supervised_kl"]   # 140
MY_BIGGEST_STEP = "supervised_frozen"                                      # +787
MY_OUR_ANALOGUE_OF_KL = "KLPRIOR"
MY_WHY_NO_380 = """At coef 0.1 the term did not bind (drift matched the unanchored arm) and from update 200 its gradient, growing with log(pi/prior), destabilised PPO; AlphaStar tuned the coefficient and measured after far more games."""
```
