# Solutions: exploration and shaping

Each block replaces the TASK cell of the same name.

## shaping

```python
def shaped_reward(phi_now, phi_next, gamma, scale):
    return scale * (gamma * phi_next - phi_now)

MY_TELESCOPE_SUM = 0.0
```

## good_starts

```python
def bucket_weight(rate, r_min, r_max, replay_share, probe_share, unknown_w=1.0):
    if rate is None:
        return unknown_w
    if rate > r_max:
        return replay_share
    if rate < r_min:
        return probe_share
    return 1.0

MY_WEIGHTS = [1.0, 0.2, 1.0, 0.1]
```

## rnd

```python
MY_BONUSES = [0.02, 0.005, 0.0]                   # the game-ending move gets no bonus
MY_WHY_FALL = "predictor_learned_visited"
MY_NOISY_TV = "target_fixed_and_deterministic"
MY_BONUS_SHARE = 0.034 / 2                        # about 0.017
MY_VERDICT = "no_gain"
```

## reply

```python
MY_TARGET_PLY0 = 11        # the opponent's move at ply 1
MY_TARGET_PLY2 = 13        # the game does not end at ply 2 and ply 3 exists; ply 3's move ends the game
MY_FRESH_LOSS = 0.15 * math.log(20)        # 0.449
MY_WHY_NARROW = "self_prediction"
```
