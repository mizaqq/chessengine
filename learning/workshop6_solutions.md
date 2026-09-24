# Workshop 6 solutions
Only after a check failed twice. One block per task, in notebook order.

## gifts

```python
MY_FLAGS = {"a": {"mate": True, "material": False}, "b": {"mate": False, "material": True}, "c": {"mate": False, "material": False}}
def loss_share_with_gift(a):
    return a["losses_with_punished_gift"] / a["losses"]
MY_BETTER_PUNISHER = "network"
MY_WHY_LOSE = "rate"
```

## control

```python
def separated(a, b):
    (_, ca), (_, cb) = elo(a), elo(b); return ca[0] > cb[1] or cb[0] > ca[1]
def gain(arm, start="LONG_NOBN"):
    return elo(arm)[0] - elo(start)[0]
MY_BEFORE = "cannot_tell"
MY_BEST_600 = "CONTROL600"
MY_SEPARATED_600_PAIRS = set()     # 1157-1227 and 1216-1280 still overlap
MY_OPPONENT_CONTRIBUTION = "nothing"
```

## noise

```python
def half_width(name):
    _, ci = elo(name); return (ci[1] - ci[0]) / 2
MY_MEAN_HALF_WIDTH = float(np.mean([half_width(n) for n in ELO if have(n)]))
def spread(names):
    es = [elo(n)[0] for n in names]; return max(es) - min(es)
MY_RUN_TO_RUN_BAND = max(spread(t) for t in LEVEL_TRIPLES)
MY_REAL_DIFFERENCES = {p for p in CANDIDATES if abs(elo(p[0])[0] - elo(p[1])[0]) > MY_RUN_TO_RUN_BAND and separated(*p)}
```

## capacity

```python
def receptive_side(blocks, convs_per_block=2, input_convs=1):
    return 1 + 2 * (input_convs + convs_per_block * blocks)
MY_BLOCKS_TO_SEE_BOARD = next(b for b in range(0, 20) if receptive_side(b) >= 15)   # 3
MY_WIDTH_GAIN = elo("SLHI2_384")[0] - elo("SLHI2_256")[0]
MY_DEPTH_GAIN = elo("SLHI2_256x20")[0] - elo("SLHI2_256")[0]
MY_DATA_GAIN = elo("SLHI4_256")[0] - elo("SLHI2_256")[0]
MY_SEPARATED_PRIORS = {k for k, n in (("width", "SLHI2_384"), ("depth", "SLHI2_256x20"), ("data", "SLHI4_256")) if separated("SLHI2_256", n)}
MY_AZ_BLOCKS, MY_AZ_FILTERS = 19, 256
MY_40_DAYS_GAME = "go"
MY_AZ_CHESS_HOURS = 9
MY_AZ_ADVANTAGE = "data"
```

## ceiling

```python
if have("LONG_WIDE384"):
    _w, _c = elo("LONG_WIDE384")[0], elo("CONTROL600")[0]
    MY_CEILING_VERDICT = "level" if not separated("LONG_WIDE384", "CONTROL600") else ("wide_higher" if _w > _c else "wide_lower")
else:
    MY_CEILING_VERDICT = "level"
```

## prior

```python
def rl_gain(prior, arm):
    return elo(arm)[0] - elo(prior)[0]
MY_GAINS = {"two_months": rl_gain("SLHI2_256", "REHEARSE_NOBN_F"), "four_months": rl_gain("SLHI4_256", "DATA4_256")}
MY_ABSOLUTE_DIAL = "ladder"
MY_WHY_NOT_TOP1 = "it_measures_agreement_not_winning"
```

## predictions

```python
def verdict(lo, hi, actual):
    return "hit" if lo <= actual <= hi else ("over" if actual < lo else "under")
MY_VERDICTS = [verdict(lo, hi, a) for _, lo, hi, a in PREDICTIONS]
MY_HITS = MY_VERDICTS.count("hit")
def _miss(kind):
    m = {v for v, k in zip(MY_VERDICTS, KIND) if k == kind and v != "hit"}
    return "mixed" if len(m) > 1 else (m.pop() if m else "hit")
MY_INTERVENTION_MISS = _miss("intervention")
MY_DATA_MISS = _miss("data")
```

## chaining

```python
def marker_waited_on(driver_path):
    m = re.search(r'until grep -q "([^"\\]+)\\\|Traceback"', Path(driver_path).read_text())
    return m.group(1) if m else None
MY_DEPTH_WAITS_ON = marker_waited_on("experiments/width/run_depth20.sh")
MY_WIDE_WAITS_ON = marker_waited_on("experiments/width/run_long_wide384.sh")
MY_WHY_MARKER = "elo_written_before_matrix"
```
