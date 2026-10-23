# Solutions: PPO

Each block replaces the TASK cell of the same name.

## ppo_loss

```python
def clipped_surrogate(new_logp, old_logp, adv, eps):
    ratio = torch.exp(new_logp - old_logp)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - eps, 1 + eps) * adv
    return -torch.min(unclipped, clipped).mean()

ZERO_GRADIENT = {"s1": True, "s2": False, "s3": True, "s4": False}
```

## diagnostics

```python
def clip_fraction(ratio, eps):
    return ((ratio - 1).abs() > eps).float().mean()

def approx_kl(old_logp, new_logp):
    return (old_logp - new_logp).mean()
```

## bn_mode

```python
RATIO_IS_ONE_IN_MODE = "eval"
```

## signature

```python
def classify(logs, target_kl=0.02):
    return "blow-up" if max(e["mean_approx_kl"] for e in logs) > 2 * target_kl else "drift"
MY_CLASS = {"KLPRIOR": "blow-up", "ZD": "blow-up", "REHEARSE": "blow-up", "LONG256X": "drift", "NOPOOL": "drift", "DECAY": "drift"}
MY_REHEARSAL_CE_DIRECTION = "rising"
MY_RISING_CE_MEANS = "optimizer_instability"
```
