## ADDED Requirements

### Requirement: Replay of recent rollouts
With `replay_rollouts` K > 1 and the shared network, the update SHALL train on the newest rollout plus up to K − 1
previous rollouts, each kept with:
- its steps, including the behaviour log-probability mu(a) recorded at collection;
- the position after its last step, for bootstrapping.

Before the update, the current network SHALL re-evaluate every replayed learner ply (log pi(a) and V) and every
rollout's bootstrap. With K = 1 the system SHALL behave exactly as without this option.

#### Scenario: Buffer of four
- **WHEN** K = 4 and 6 updates have run
- **THEN** update 6 trains on the rollouts of updates 3, 4, 5 and 6, and `replay_stale_share` is 0.75 when all four
  have the same number of learner plies

#### Scenario: Off by default
- **WHEN** K = 1
- **THEN** advantages, targets and the update equal those of today's PPO for the same rollout and network

### Requirement: V-trace advantages and targets
For one side's own plies, walked backwards like GAE (opponent plies pass through, and a game's end cuts the chain with
its terminal reward), the system SHALL compute, with V the current value and ratio_t = pi(a_t)/mu(a_t):
- rho_t = min(rho_bar, ratio_t) and c_t = lambda·min(c_bar, ratio_t);
- delta_t = rho_t·(r_t + gamma·V(next own position) − V(s_t));
- the target correction d_t = delta_t + gamma·c_t·d_(next own ply), with target v_t = V(s_t) + d_t;
- the advantage A_t = (r_t + gamma·V(next own position) − V(s_t)) + gamma·lambda·d_(next own ply).

When every ratio is 1, A_t and v_t SHALL equal the GAE advantage and target.

#### Scenario: On-policy equals GAE
- **WHEN** one side has two own plies with V = (0.2, 0.1) and no shaping, the game ends after the second with reward
  +2 (folded in as gamma·2, as GAE does), gamma = 0.99, lambda = 0.95, and both ratios are 1
- **THEN**:
  - delta = (0.99·0.1 − 0.2, 0.99·2 − 0.1) = (−0.101, 1.88);
  - d = (−0.101 + 0.99·0.95·1.88, 1.88) = (1.667, 1.88);
  - the targets are (1.867, 1.98);
  - the advantages equal GAE's, (1.667, 1.88).

#### Scenario: A move the policy now dislikes is down-weighted
- **WHEN** the same plies have ratios (1, 0.25)
- **THEN**:
  - rho_2 = 0.25 and d_2 = 0.25·1.88 = 0.47;
  - d_1 = −0.101 + 0.99·0.95·0.47 = 0.341;
  - the targets are (0.541, 0.57);
  - A = (0.341, 1.88). The second ply's 0.25 weight enters the loss through rho, not the advantage.

#### Scenario: Ratios are capped at one
- **WHEN** a ratio is 3 with rho_bar = c_bar = 1
- **THEN** rho = 1 and c = lambda

### Requirement: Decoupled clipped surrogate
With replay on, each sample's policy loss SHALL be −rho_s·min(r_s·A_s, clip(r_s, 1 − eps, 1 + eps)·A_s), where:
- r_s = pi_theta(a_s)/pi_start(a_s), with pi_start the policy at the start of this update;
- rho_s = min(rho_bar, pi_start(a_s)/mu(a_s)) carries no gradient.

The KL stop and the clip diagnostics SHALL be measured against pi_start.

#### Scenario: Fresh sample
- **WHEN** a sample is from the newest rollout without exploration noise
- **THEN** pi_start = mu, rho = 1, and the term equals today's clipped surrogate

#### Scenario: Stale sample
- **WHEN** pi_start(a)/mu(a) = 0.5, r = 1 and A = 2
- **THEN** the sample's loss is −0.5·2 = −1.0

### Requirement: Replay diagnostics
With replay on, each update SHALL log:
- `replay_rho_mean`: the mean of rho over the learner plies;
- `replay_rho_clipped`: the share of plies with pi_start/mu > rho_bar;
- `replay_stale_share`: the share of plies not from the newest rollout.

#### Scenario: Logged fields
- **WHEN** an update with K = 4 runs
- **THEN** the log contains `replay_rho_mean`, `replay_rho_clipped` and `replay_stale_share`
