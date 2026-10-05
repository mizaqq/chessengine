## Context

`scripts/pretrain_human.py` trains a fresh `ChessPolicyProbs` with Adam (lr 1e-3, batch 256) on `.npz` files whose
rows carry `obs`, `mask`, `action` and `z`:
- `z` is the game result from the mover's side: ±1 for a decisive game, ±0.25 for a draw.
- The loss is CE + 0.01 × MSE.
- `slhi4_256` (256×10) took 9,877 s for 2 epochs on `human_hi4_train.npz` (11.4M positions).
- Its held-out value MSE was 0.877, close to Var(z), so its value head barely predicts results.

See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**
- AWR as an option of the existing script, so BC and AWR differ only in the per-position weight.
- A fair control: same start, same data order (same seed), same lr, and the same mean step size.

**Non-Goals:**
- IQL, i.e. expectile V and a Q head (the next change).
- A separate value network as in the paper; we use the shared value head.
- Changing RL training.

## Decisions

1. **Init from a checkpoint** (`--init-from <dir>`). It loads through `load_models` / `architecture_of`, so the shape
   comes from the checkpoint. A fresh Adam is used: the prior's optimizer state was not saved by pretraining.
2. **Value-only phase** (`--value-only`):
   - The forward pass uses `detach_value=True`, which already exists from the value-learning change. Only the value
     loss is backpropagated, so only `value_head.*` receives gradient.
   - The run saves VFIT. All three arms start from VFIT, so V is the same for both AWR arms, and BC1 starts from
     the same policy.
3. **AWR weight**:
   - The weight is computed under `no_grad` from the batch's own forward pass. V is the current value head, which
     keeps training on (V − z)² alongside, as in the paper's alternating fit.
   - Alternative: freeze V at VFIT's. That is simpler to reason about, but the trunk moves under AWR, so a frozen
     head's V would drift off. Rejected.
4. **Normalisation to mean 1 per batch.** This is a deviation from the paper, which does not normalise.
   - Without it, the mean weight scales the effective learning rate (about 1.5× at beta 1 and about 3.8× at beta 0.5
     for z = ±1 and V ≈ 0). The arms would then differ in step size as well as in weighting.
   - With it, the arms differ only in which positions count. Recorded as a deviation.
5. **Diagnostics:**
   - mean raw weight, clip fraction and effective sample fraction per logged step;
   - the value head's explained variance in `evaluate`, for all runs.
6. **Driver** `experiments/offline-rl/run.sh`, in this order:
   - VFIT (0.25 epoch, value only);
   - BC1, AWR1 and AWR05 (1 epoch each, lr 1e-4, seed 0);
   - a 400-game ladder each;
   - 400 games head to head per pairing between `slhi4_256`, BC1, AWR1 and AWR05.

Hyperparameters:
- `--awr-beta` (1.0 and 0.5): the temperature on z − V.
  - Large (→ ∞): every weight goes to 1, which is behaviour cloning.
  - Small (→ 0): the weight concentrates on the best few advantages. Learning becomes "copy only the luckiest
    moves", with a tiny effective sample and high variance.
  - At 1, an advantage of ±2 maps to weights of 7.4 and 0.14.
- `--awr-max-weight` omega_max (20, the paper's value): the clip on the raw weight.
  - Low (→ 1): positive advantages stop counting extra, which is close to behaviour cloning restricted to lost
    positions.
  - None: a single exp(4/beta) outlier can dominate a batch, and the paper notes such weights "can cause gradients
    to explode".
- `--value-only` steps (0.25 epoch ≈ 11k batches): how long V is fitted before AWR.
  - 0 means the weights come from the prior's barely-fitted head.
  - Longer gives diminishing returns, because the result of a human game is mostly unpredictable from one position.
- `lr` (1e-4 for every arm): a fine-tuning rate, 10× below the original pretraining. At 1e-3, one epoch would move
  the prior far and the comparison would mostly measure that.

## Risks / Trade-offs

- [V explains almost nothing, since VFIT's explained variance is near 0] → The advantage is then z − constant, and
  AWR acts as reward-weighted cloning. This is still a meaningful test; the explained variance is logged so the
  result can be read either way.
- [Whole-game z marks a loser's good moves as bad] → It is inherent to the label. Beta controls how hard this bites.
  It is the lesson and the motivation for IQL.
- [AWR imitates the stronger side of each game, which is partly a player-strength filter] → This is the mechanism,
  not a bug. Noted in "What to understand".
- [BatchNorm statistics drift during fine-tuning] → The same holds for all arms. RL later freezes them as usual.
- [One epoch is 1.4 h per arm] → Three arms plus VFIT come to about 4.5 h, plus about 1.5 h of evaluation. It runs
  after B64L.

## Migration Plan

All options are off by default, and existing commands behave the same. Checkpoints are standard
`ChessPolicyProbs` files, so RL can start from any arm with `init_from`.
