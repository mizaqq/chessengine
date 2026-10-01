## Context

`ChessPolicyProbs` is one trunk feeding two heads. The value head ends in `Linear(128, 1)`; its output is
regressed with MSE (`value_loss = (value - target)^2`) inside `update_model`, weighted by `value_coef` (0.5, the
PPO preset). The whole loss backpropagates through the shared trunk. Self-imitation (`sil_update`) runs after
each update with its own small value term (weight 0.01). Rollouts, bootstraps, probes and evaluations all read
the scalar `value` from `forward`. See proposal.md for the motivation.

## Goals / Non-Goals

**Goals:**
- PPG's single-network variant and an HL-Gauss head, each behind its own flag, each usable alone.
- `forward` keeps returning (probs, scalar V), so no consumer outside the losses changes.
- Old checkpoints load unchanged, and scalar checkpoints start a binned run.

**Non-Goals:**
- PPG with two networks, or an auxiliary value head on the policy (the paper's dual variant).
- An opponent-aware value head (a follow-up candidate).
- Changing the pretraining script's value head.
- Changing SIL's value term. It stays MSE on the expected value, weight 0.01, through all parameters. Under PPG
  this is a small known leak of value gradient into the trunk, kept for comparability with every earlier run.

## Decisions

1. **Model.**
   - `ChessPolicyProbs(num_filters, num_blocks, value_bins=1, value_min=-2.2, value_max=2.2)`.
   - `forward(obs, mask, detach_value=False, return_value_logits=False)` feeds `x.detach()` to the value head when
     asked. With bins, it returns V = softmax(logits) · centres (and the logits when asked).
   - `architecture_of` reads the bins from `value_head.6.weight` (a new key `value_bins`).
   - A loader helper copies every tensor whose shape matches, so a scalar checkpoint fills a binned model except
     `value_head.6`.
   - Alternative: a separate head module. Rejected, because it would change every state-dict key.
2. **The value loss is one function** `value_loss(model_out, target, bins)`: MSE for 1 bin, HL-Gauss
   cross-entropy otherwise. The target distribution comes from the normal CDF at the bin edges, with sigma =
   ratio x width, targets clipped to the range, renormalised. `update_model` calls it in the policy phase and
   the auxiliary phase.
3. **PPG policy phase.** `update_model(..., detach_value=True)` passes `detach_value` to forward, so the value
   loss only trains the value head (paper: "we detach the value function gradient at the last layer shared
   between the policy and value heads").
4. **PPG buffer and auxiliary phase** (`src/training/ppg.py`):
   - After each update, the learner batch's `obs`, `legal_mask` and `target` go into a list, about 1,000 plies
     per update and about 30k for 32 updates (~150 MB of observations).
   - On the phase: freeze a copy of the model as pi_start. Then run `ppg_aux_epochs` x `ppg_aux_minibatches`
     steps of `value_loss(all params) + beta_clone * KL(pi_start || pi)`, over legal moves, computing pi_start
     per minibatch under no_grad, so no probability table is stored.
   - It uses the learner's optimizer (paper: one Adam). Gradient clipping is as in the policy phase.
   - Alternative: store pi_start's probabilities. Rejected: 30k x 4674 floats ≈ 560 MB.
5. **Warm-up** (`value_warmup_updates`): during the first W updates, `update_model` runs with a flag that keeps
   only the value loss and computes it on a detached trunk. SIL and rehearsal are skipped, so the policy is
   bit-identical. The optimizer then only steps the value head: the other parameters have no gradient, and Adam
   skips them.
6. **Explained variance** is computed in the training loop from the learner batch's `target` and `old_value`
   before the update (Huang et al. 2022's diagnostic), and logged as a windowed mean.
7. **Calibration script** `scripts/value_calibration.py <dump.json>`: prints the analysis from
   `calibration_PLAIN2_prior.txt` (overall correlation and mean gap, after-gift vs after-safe, and V-matched
   bins).

Hyperparameters:
- `ppg_interval` N_pi (32): policy updates between auxiliary phases.
  - Smaller means value distillation happens more often, which costs time, and the paper warns that frequent
    auxiliary phases hurt ("relatively infrequent auxiliary phases are critical").
  - Larger means a staler buffer and fewer phases (only 18 in a 600-update run at 32).
- `ppg_aux_epochs` E_aux (6): passes over the buffer per phase. More passes fit V harder to old targets. At 0
  there is no auxiliary phase, only the detach.
- `ppg_beta_clone` (1.0): how firmly the policy is held during the phase.
  - At 0, value training through the trunk moves the policy freely (interference returns).
  - Very large values freeze the trunk's policy-relevant features and blunt the value benefit.
- `value_bins` m (51 for HLG): the histogram resolution. At 1 the head is today's scalar MSE. Too few bins blur V
  (a 3-bin WDL cannot tell γ^10 x 2 from 2); too many make each bin rarely hit.
- `value_min` / `value_max` (−2.2 / +2.2): the covered range. Our returns lie in [−2, +2], and the margin keeps
  the extreme targets off the edge bins.
- `value_sigma_ratio` (0.75, the paper's recommendation "distributes mass to approximately 6 locations"). At 0 it
  becomes two-hot/one-hot (the paper reports this as worse). Large values smooth V into a blur.
- `value_warmup_updates` (20 for HLG): updates of value-only training before the policy trusts the new head.
  - 0 means the first ~20 updates' advantages come from a random head.
  - Long warm-ups waste updates.

8. **Warm start of a binned head from a scalar one** (added during apply, owner's option 1):
   - Bin i's weights = k c_i x the scalar head's weights, with k = 1 / mean(c²).
   - The starting distribution p_i ∝ exp(k c_i V_old) has a mean that tracks V_old (0.5 → 0.49, 1.5 → 1.2), so
     the warm-up refines the head instead of learning it from scratch.
   - Smoke run: explained variance 0.50-0.65 from update 1, against 0.007 for a random head.
   - Alternatives: a 150-update warm-up (costs a quarter of the budget), or a higher value-head lr (no source).

## Risks / Trade-offs

- [The HL-Gauss CE has a different scale from MSE at the same `value_coef`] → CE at a good fit is ~1.5-2 nats vs
  MSE ~0.5-1. The value gradient on the trunk is larger. Watch grad norm and human_top1. With PPG off (the HLG
  arm), the trunk sees it; a follow-up could scale `value_coef`.
- [The fresh head plus warm-up is not enough, so advantages stay poor early] → Explained variance shows it. The
  warm-up length is a key.
- [PPG's detach removes a useful value signal from the trunk in the policy phase] → The paper's concern "the value
  function might be unable to train well during the policy phase with the detached gradient"; it reports it
  trains fine. Explained variance will show it for us.
- [Rehearsal interacts with the auxiliary phase] → Rehearsal is in the policy phase only. The clone term holds
  the policy in the auxiliary phase, so human_top1 should not move. It is logged.
- [Memory for the PPG buffer] → About 150 MB of observations, fine on this machine.

## Migration Plan

New keys, off by default. Old checkpoints load (bins = 1 is read from the weights). Arms are launched with
`experiments/value/run_value.sh PPG|HLG|PLAIN3` from PLAIN2. PLAIN3 runs only if an arm meets the proposal's
increase rule. Binned checkpoints load in every evaluation script through `load_models`.
