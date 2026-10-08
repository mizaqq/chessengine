## Context

`run_chess_training` collects one rollout per update (`steps_data`, a list of `StepRecord`, plus the final `env_step`).
`compute_gae_for_model` walks each side's own plies backwards using the stored `old_value`. `_gather_side` builds the
learner batch, and `update_model` runs PPO with the ratio against the stored `old_log_prob`. On noisy (exploration or
guide) boards the stored log-probability is that of the behaviour mixture. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**
- Replay of K rollouts with V-trace, which reduces exactly to today's path at K = 1.
- Decoupled PPO, so the existing guards (the clip and the KL stop) keep working on replayed data.

**Non-Goals:**
- Asynchronous actors (IMPALA's architecture). Collection stays synchronous.
- Separate white/black networks (replay requires the shared network).
- Replay for the exploiter or PPG paths. With replay on these are rejected at config time. SIL keeps its own buffer
  and step after the PPO update, so it runs unchanged (found in the smoke run: the recipe has SIL on).

## Decisions

1. **The buffer** keeps the last K `(steps_data, boot, final_material)` tuples, where `boot` is a small record with the
   final `obs`, `current_player` and `legal_actions_mask`, enough for `_compute_bootstrap`. Steps are plain tensors, so
   storing them is cheap (about 1k plies per rollout).
2. **Re-evaluation at the start of an update** (no grad, the current model = pi_start):
   - for every replayed step, forward the learner plies to get log pi_start(a) and V_start;
   - recompute every rollout's bootstrap.
   - The newest rollout is re-evaluated too, so its V and log-prob equal the stored ones up to float noise. The
     equivalence test at K = 1 therefore compares against the stored values within a tolerance.
3. **`compute_vtrace_for_model`** has the same signature as GAE plus `values` (a list of [num_envs] tensors),
   `log_ratio` (log pi_start − log mu, per step), `rho_bar` and `c_bar`. The walk and the terminal handling (the
   reward folded in as gamma·terminal, as in GAE) are unchanged. It returns advantages, targets and rho.
4. **The batch:**
   - `old_log_prob` is set to log pi_start, so the clip ratio and the KL stop are against the proximal policy;
   - `old_value` is set to V_start;
   - a new key `is_weight` holds rho_s;
   - `update_model` multiplies the per-sample surrogate by `is_weight` when the key is present (no key gives the
     current behaviour). `ppo_policy_loss` gains an optional `weight` argument.
5. **Noisy boards:**
   - Without replay, the ratio is taken against the behaviour mixture b, so off-policy noise is already corrected inside
     the clip.
   - With replay, rho = min(1, pi_start/b) corrects it and the clip is around pi_start.
   - Recorded as a behaviour change that only applies with replay on.
6. **Config:**
   - `replay_rollouts` (1);
   - `vtrace_rho_bar` (1.0);
   - `vtrace_c_bar` (1.0).
   - `ppo_epochs` is set by the driver (4 for VT4).
   - K > 1 requires `shared_network` and no exploiter or PPG.

Hyperparameters:
- **K** (`replay_rollouts`, 4): the number of rollouts in each update.
  - At 1 there is no replay.
  - Larger means a bigger batch from the same games, but older data. When the policy has moved, rho is capped, and the
    old plies count less and bias the value toward mu's.
- **rho_bar** (1): the cap on the policy-gradient and TD weight. IMPALA: "rho_bar impacts the nature of the value
  function we converge to". At infinity it is the unbiased value of pi, with high variance. Near 0 the value converges
  to mu's (stale). Of [1, 10, 100], 1 worked best in the paper.
- **c_bar** (1): the cap on the trace, i.e. how far a correction propagates back. It affects speed and variance, not the
  fixed point. At 0 it is one-step TD.
- **ppo_epochs** (4 with K = 4, changed from 1 after the smoke run): 16 optimizer steps per update on 1k-ply minibatches,
  exactly B64's optimisation, so VT4 differs from B64 only in where the data comes from. Each ply is used 16 times
  (4 updates × 4 epochs). V-trace's ratios and the KL stop correct and bound that reuse. With 1 epoch the smoke run took
  4 steps per update and moved the policy at a quarter of B64's rate (KL 0.002).

## Risks / Trade-offs

- **[Most old plies are capped, rho ≪ 1, so the replay adds little]** → `replay_rho_mean` and `replay_rho_clipped` show
  it. Our per-update KL is about 0.01, so ratios should stay close to 1 for a few updates.
- **[Re-evaluating 4k plies costs a forward pass]** → About 1 s at batch 1024. It is measured in the smoke run.
- **[The pool boards' opponent plies]** are not learner plies. They pass through the walk as today.
- **[Bias from rho_bar = 1]** → It is the paper's choice. The diagnostics show how often it binds.

## Migration Plan

Off by default (K = 1). The equivalence test guards today's path. The driver is `experiments/vtrace/run.sh VT4`.
