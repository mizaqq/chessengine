# Workshop 5 solutions
Only after a check failed twice. One block per task, in notebook order.

## symptoms

```python
def alarm_update(logs):
    return next((e["episode"] for e in logs if e.get("alarm_stop")), None)
_al = {n: alarm_update(load_run(n)[0]) for n in COLLAPSED}
MY_EARLIEST = min(_al, key=_al.get)      # BROAD (100)
MY_LATEST = max(_al, key=_al.get)        # DECAY (600)
MY_NO_ALARM = {n for n in COLLAPSED + SURVIVED if alarm_update(load_run(n)[0]) is None}
MY_LOW_ENTROPY_AT_ALARM = {n for n in COLLAPSED if load_run(n)[0][-1]["mean_entropy_normalized_game"] < 0.2}
```

## signature

```python
def classify(logs, target_kl=0.02):
    return "blow-up" if max(e["mean_approx_kl"] for e in logs) > 2 * target_kl else "drift"
MY_CLASS = {"KLPRIOR": "blow-up", "ZD": "blow-up", "REHEARSE": "blow-up", "LONG256X": "drift", "NOPOOL": "drift", "DECAY": "drift"}
MY_REHEARSAL_CE_DIRECTION = "rising"
MY_RISING_CE_MEANS = "optimizer_instability"
```

## elimination

```python
PROBES = {"self-imitation replay": "NOSIL100", "guided demonstrations": "NOGUIDE100", "value loss on the trunk": "VC01", "entropy bonus": "ENT0", "learning rate": "LR5"}
def ruled_out(probe_logs, base_logs, episode=100, floor=0.8):
    return at(probe_logs, episode, "mean_prior_kl") >= floor * at(base_logs, episode, "mean_prior_kl")
MY_RULED_OUT = {h: ruled_out(load_run(a)[0], _base_logs) for h, a in PROBES.items()}   # all True
MY_SURVIVOR = "BatchNorm refresh"
```

## feedback_loop

```python
MY_LOOP_INGREDIENTS = {"gradient steps", "statistics refresh"}
MY_WHY_OFFLINE_MISSED = "no_gradient_steps"
def growth(logs, key, a, b):
    return at(logs, b, key) / at(logs, a, key)
_rd, _ = load_run("REHEARSE_D")
MY_GRAD_NORM_GROWTH = growth(_rd, "mean_grad_norm", 100, 200)
MY_SENTENCE = """The probe refreshed the statistics once without training on the result, so it measured a single lap of a loop whose damage comes from gradient steps taken on the mis-normalised network feeding back into the next refresh."""
```

## batchnorm

```python
def bn_eval(x, running_mean, running_var, gamma=1.0, beta=0.0, eps=1e-5):
    return gamma * (x - running_mean) / math.sqrt(running_var + eps) + beta
MY_OUT_SL = bn_eval(2.0, 0.0, 1.0)            # ~2.0
MY_OUT_REFRESHED = bn_eval(2.0, 0.5, 0.04)    # ~7.5
MY_EFFECT = "amplified"
MY_MODE_DURING_UPDATE = "eval"
MY_STATS_USED_IN_EVAL = "running"
MY_REFRESHES_PER_UPDATE = 1
```

## design

```python
DIALS = ("rehearsal", "lr_schedule", "bn_refresh", "opponent_pool")
MY_PLAIN_REMOVES = "rehearsal"
MY_F_CHANGES = "lr_schedule"
def grad_range(logs):
    vals = [e["mean_grad_norm"] for e in logs if e.get("mean_grad_norm") is not None]
    return (min(vals), max(vals))
_pl_logs, _ = load_run("NOBN_PLAIN"); _f_logs, _ = load_run("REHEARSE_NOBN_F")
MY_PLAIN_GRAD_RANGE = grad_range(_pl_logs)
MY_F_PRIOR_SCORE_600 = at(_f_logs, 600, "prior_score")
MY_PLAIN_TESTS = "cause"
```

## buys

```python
_pl_logs, _ = load_run("NOBN_PLAIN"); _nb_logs, _ = load_run("REHEARSE_NOBN")
MY_TOP1_600 = (at(_pl_logs, 600, "human_top1"), at(_nb_logs, 600, "human_top1"))                       # (0.41, 0.474)
MY_ENTROPY_600 = (at(_pl_logs, 600, "mean_entropy_normalized_game"), at(_nb_logs, 600, "mean_entropy_normalized_game"))   # (0.26, 0.45)
def intervals_overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1]
MY_LADDER_DIFFERENT = not intervals_overlap(elo("long_NOBN_PLAIN")["ci95"], elo("long_REHEARSE_NOBN")["ci95"])   # False
MY_MATCH_SCORE = wins("matrix_rehearse_night4.json")[0]["table"]["NOBN_PLAIN"]["REHEARSE_NOBN"]     # 0.465
MY_REHEARSAL_BUYS = "breadth"
```

## predictions

```python
PREDICTIONS = {
    "KLPRIOR never trips the alarm": ("KLPRIOR", "no_alarm"),
    "PFSP trips later than 300": ("PFSP", "alarm_after_300"),
    "ZIEGLER alarm later than 300 or never": ("ZIEGLER", "alarm_after_300_or_never"),
    "BROAD alarm later than 300": ("BROAD", "alarm_after_300_or_never"),
    "REHEARSE_D holds to 600": ("REHEARSE_D", "no_alarm"),
    "REHEARSE_NOBN holds past 250 with a flat gradient norm": ("REHEARSE_NOBN", "alarm_after_250_or_never"),
}
def verdict(logs, claim):
    a = alarm_update(logs)
    if claim == "no_alarm": return "right" if a is None else "wrong"
    if claim == "alarm_after_300": return "right" if a is not None and a > 300 else "wrong"
    if claim == "alarm_after_300_or_never": return "right" if a is None or a > 300 else "wrong"
    if claim == "alarm_after_250_or_never": return "right" if a is None or a > 250 else "wrong"
MY_VERDICTS = {name: verdict(load_run(arm)[0], claim) for name, (arm, claim) in PREDICTIONS.items()}
MY_PATTERN = "optimism_about_stability"
MY_METHOD_RULES = """A running shell script is read as it executes, so editing it changes what runs next; put follow-ups in a new file. A long run needs a reminder for the moment its evaluation finishes, so the next decision is made on the full result."""
```

## ceiling

```python
RUOSS = {"AlphaZero policy net, 1 node": 1777, "Leela policy net, 1 node": 2292, "DeepMind 270M (internal)": 2299, "DeepMind 270M vs humans": 2895}
LONG_LADDERS = ["long_SLHI2_256", "long_DECAY", "long_ZIEGLER", "long_REHEARSE_D", "long_REHEARSE_NOBN", "long_NOBN_PLAIN", "long_REHEARSE_NOBN_F"]
MY_BEST_400 = max(((n, elo(n)["elo"]) for n in LONG_LADDERS), key=lambda t: t[1])    # ("long_NOBN_PLAIN", 1130)
MY_GAP_TO_LEELA_POLICY = 2292 - MY_BEST_400[1]
MY_SAME_SCALE = False
MY_HUMAN_VS_BOT_REASON = "humans_resign"
MY_TRAINED_WITHOUT_ANY_SEARCH = {"REHEARSE_NOBN_F"}
MY_AMORTISED = "b"
```
