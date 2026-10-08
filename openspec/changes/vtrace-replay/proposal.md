## Why

The only RL lever that has moved the plateau is a bigger batch: B64 (64 boards, about 4k plies per update) laddered
1401 against about 1360 at 16 boards. B64 buys the batch by playing 4× the games. V-trace buys it by reusing the last
few rollouts, corrected for the policy having moved since they were played (Espeholt et al. 2018).

The owner chose V-trace as the next technique in the learning queue (2026-10-08: "go vtrace"). The owner agreed to
K = 4, decoupled PPO and caps at 1 ("yes"). The 1 pass per update the owner first agreed to was changed to 4 after the smoke run ("yes", 2026-10-08): 1 pass gave only 4 optimizer steps per update against B64's 16, and KL 0.002, so VT4 would have lost on learning speed alone.

## What Changes

- **Replay of the last K rollouts** (`replay_rollouts`, default 1 = today). With K > 1, every update trains on the new
  rollout plus the K − 1 before it (shared network only).
- **V-trace advantages and targets** (`src/model/returns.py`):
  - the same two-player own-step walk as GAE, with the current V and capped importance ratios:
    rho_t = min(rho_bar, pi/mu) and c_t = lambda·min(c_bar, pi/mu);
  - mu is the stored behaviour log-probability, and pi is the policy at the start of the update;
  - with every ratio at 1 the advantages and targets equal GAE's exactly.
- **Decoupled PPO** (Hilton et al. 2021):
  - the clip ratio is taken against the policy at the start of the update (the proximal policy), not against mu;
  - each sample's surrogate is weighted by rho = min(rho_bar, pi_start/mu) (the behaviour correction);
  - with K = 1 and no exploration noise the update is identical to today's.
- **New log fields:** `replay_rho_mean`, `replay_rho_clipped` (the share of ratios capped) and `replay_stale_share`.
- **Experiment VT4:** R0 + 600 at 16 boards with K = 4, `ppo_epochs` 4 (16 steps on 1k-ply minibatches, as B64), rho_bar = c_bar = 1 and lambda 0.95. It is
  compared with B64 (the same batch, all fresh, 4× the games) and R0L (16 boards, fresh, twice VT4's games).

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `policy-update`: an optional replay of the last K rollouts with V-trace targets and the decoupled PPO surrogate.

## Alternatives considered

- **IMPALA's plain V-trace actor-critic** (Espeholt et al. 2018, https://arxiv.org/abs/1802.01561): the rho-weighted
  policy gradient on r + gamma·v_{s+1} − V, with no clipping. It would drop our PPO guards (the clip and the KL stop).
- **Plain PPO over the replayed data:** ratios against the stale mu push most old plies outside the clip band, so their
  gradient is zero. Hilton et al. 2021 (https://arxiv.org/abs/2110.00641) decouple the "proximal policy" from the
  "behavior policy" precisely to use "aged or stale training data".
- **A bigger batch by more boards** (B64, Berner et al. 2019, https://arxiv.org/abs/1912.06680): already measured. It is
  the comparison arm.

## How we will know it worked

- **Strength:**
  - VT4's 400-game ladder vs B64 (1401) and R0L (1359);
  - 400 games each: VT4 vs B64, VT4 vs R0L, VT4 vs R0.
  - "Replay works" if VT4 scores ≥ 0.54 vs R0L, or ≥ 0.50 vs B64 with less wall-clock.
- **Replay health:**
  - the share of capped ratios (if almost every old ply is capped, the replay carries little);
  - the mean rho;
  - KL, grad norm (B64 halved it to 0.41; does VT4?), entropy and prior_score.
- **Time per update:** VT4 vs B64 (16.8 s) and R0L (5.5 s).

Owner's prediction: _not asked (optional)._ Claude's expectation: VT4 between R0L and B64, closer to B64, at about
60% of B64's time.

## What to understand

- Why old data needs an importance correction, and why the ratio is capped: rho_bar sets which policy's value you
  converge to, and c_bar the variance.
- That V-trace equals GAE on-policy, so the correction only switches on as data ages.
- Decoupled PPO: the proximal policy limits the step, and the behaviour policy corrects the data.
- **Outside chess:** learning from logs your own system produced under an older version (recommenders, bidding), where
  the data is cheap but stale.

## Impact

- `src/model/returns.py`: new `compute_vtrace_for_model`.
- `src/model/training.py`: the replay buffer, recomputation of pi and V on replayed steps, the IS-weighted surrogate in
  `update_model`, and the log fields.
- `src/entrypoints/train.py`, `src/configs/train_default.yaml`: keys `replay_rollouts`, `vtrace_rho_bar` and
  `vtrace_c_bar`, off by default (1).
- Tests in `tests/model/`. New driver `experiments/vtrace/run.sh`.
