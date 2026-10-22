# policy-update Specification

## Purpose
Defines how a collected rollout is turned into parameter updates for each player's
model, which algorithm is used, and what is logged so the update can be judged.

## Requirements

### Requirement: Algorithm is selected by config
The system SHALL read `algorithm` from the training config, accepting `a2c`
(default) or `ppo`, and SHALL reject any other value with an error listing the
accepted values.

#### Scenario: default is a2c
- **WHEN** the config has no `algorithm` key
- **THEN** training runs with the `a2c` behaviour

#### Scenario: unknown algorithm
- **WHEN** the config sets `algorithm: sac`
- **THEN** training refuses to start and the error lists `a2c` and `ppo`

### Requirement: Rollout stores what re-evaluation needs
For every step the rollout SHALL store the observation as the acting model saw it,
the legal mask, the action, the log-probability of the action under the
distribution it was drawn from (the network's policy, or the behaviour mixture on
boards with exploration noise), and the value at collection, without an autograd
graph. The update SHALL re-run the network on the stored observations.

#### Scenario: noisy board
- **WHEN** a move on a noisy board is drawn from `b = 0.75 * pi + 0.25 * noise` and pi(a) = 0.01, noise(a) = 0.20
- **THEN** the stored log-probability is log(0.0575), not log(0.01)

#### Scenario: stored values are detached
- **WHEN** a rollout of any length is collected
- **THEN** no stored tensor requires grad and the acting model's parameters have no
  accumulated gradient afterwards

### Requirement: A2C preset reproduces current gradient
Under `a2c`, the update SHALL perform one gradient step per model per rollout using
the whole rollout, with policy loss `-(log_prob * advantage).mean()`, value loss
`value_coef * (value - target)^2.mean()`, and the normalised-entropy bonus. The
gradient SHALL equal that of the previous implementation for the same parameters,
rollout and advantages.

#### Scenario: gradient equivalence
- **WHEN** the a2c update runs on a fixed rollout with a fixed seed
- **THEN** every parameter gradient matches a directly computed REINFORCE-with-
  baseline gradient on the same data within 1e-5

#### Scenario: model with no steps in the rollout
- **WHEN** a rollout contains no steps for one model
- **THEN** that model's parameters are unchanged and its reported step count is 0

### Requirement: PPO clipped surrogate objective
Under `ppo`, for each model the update SHALL run `ppo_epochs` passes over that
model's own steps, each pass split into `ppo_minibatches` shuffled minibatches. For
each minibatch it SHALL recompute log-probabilities and values with the current
parameters, form the ratio `exp(new_log_prob - old_log_prob)`, and use the policy
loss `-mean(min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A))` where `eps` is
`clip_epsilon`.

#### Scenario: first minibatch has ratio one
- **WHEN** the first minibatch of the first epoch is processed
- **THEN** every ratio is 1 within 1e-6, the policy loss equals `-mean(A)`, and the
  clip fraction is 0

#### Scenario: positive advantage with ratio above the clip range
- **WHEN** a sample has advantage +2, old log-prob log(0.2), new log-prob log(0.3)
  and `clip_epsilon` 0.2
- **THEN** the ratio is 1.5, the clipped term 1.2 * 2 = 2.4 is smaller than the
  unclipped 3.0, the sample contributes -2.4 to the sum and contributes no gradient
  to the policy parameters

#### Scenario: negative advantage with ratio below the clip range
- **WHEN** a sample has advantage -1, ratio 0.5 and `clip_epsilon` 0.2
- **THEN** the unclipped term is -0.5 and the clipped term is -0.8; the minimum -0.8
  is used and the sample contributes no policy gradient

#### Scenario: epochs times minibatches gradient steps
- **WHEN** a model has 180 own steps, `ppo_epochs` is 4 and `ppo_minibatches` is 4
- **THEN** the model receives 16 optimizer steps with minibatches of 45 samples

### Requirement: Normalisation statistics are fixed within an update
The system SHALL run rollout collection and the update with normalisation layers
in evaluation mode, so the probabilities re-computed by the update equal those the
rollout sampled from, and SHALL refresh the running statistics from the rollout
observations once per update.

#### Scenario: statistics refreshed and model left in eval mode
- **WHEN** one training update completes
- **THEN** the network is in evaluation mode and its BatchNorm running statistics
  differ from their values before the update

### Requirement: Shared network batches both colours
When one network plays both colours, the update SHALL treat the own steps of both
colours as a single batch (one set of epochs and minibatches, one optimizer). In
the legacy two-network mode each model SHALL be updated on its own steps only.

#### Scenario: shared mode step count
- **WHEN** the shared network has 100 white steps and 80 black steps in the rollout
  under `a2c`
- **THEN** exactly one optimizer step is taken on a batch of 180 samples

### Requirement: Advantage normalisation per minibatch
Under `ppo`, when `normalize_advantage` is true (default), advantages within each
minibatch SHALL be shifted to mean 0 and scaled to standard deviation 1 (with a 1e-8
guard) before the policy loss. Value targets SHALL NOT be normalised.

#### Scenario: single-sample minibatch
- **WHEN** a minibatch contains one sample
- **THEN** its normalised advantage is 0 and no NaN is produced

### Requirement: PPO value loss and entropy
Under `ppo`, the total loss per minibatch SHALL be
`policy_loss + value_coef * value_loss - entropy_coef * normalized_entropy` with
value loss the mean squared error between recomputed values and value targets, and
gradients clipped to `grad_clip` before each optimizer step.

#### Scenario: value coefficient scales value gradient
- **WHEN** `value_coef` is doubled and everything else is fixed
- **THEN** the gradient on value-head-only parameters doubles

### Requirement: PPO diagnostics are logged
Under `ppo`, the system SHALL record for each update the mean clip fraction (share
of samples whose ratio left [1 - eps, 1 + eps]) and the mean approximate KL
`mean(old_log_prob - new_log_prob)` across all minibatches of both models, and
include them in the windowed log summary.

#### Scenario: diagnostics present in logs
- **WHEN** training runs under `ppo` for at least one log interval
- **THEN** each log entry contains `clip_fraction` and `approx_kl` numeric fields

#### Scenario: diagnostics absent under a2c
- **WHEN** training runs under `a2c`
- **THEN** log entries do not contain PPO diagnostic fields, or contain them as null

### Requirement: PPO hyperparameters are configurable with validation
The system SHALL read `clip_epsilon` (default 0.2), `ppo_epochs` (default 4),
`ppo_minibatches` (default 4), `value_coef` (default 0.5 under ppo, 1.0 under
a2c), `normalize_advantage` (default true) and `gae_lambda` (default 0.95 under
ppo). It SHALL reject `clip_epsilon` <= 0, `ppo_epochs` < 1, or `ppo_minibatches` < 1.

#### Scenario: minibatches larger than samples
- **WHEN** a model has fewer own steps than `ppo_minibatches`
- **THEN** the update uses as many minibatches as there are samples, each of size 1,
  and does not fail

### Requirement: Punishing one-ply gifts
When `punish_epsilon` > 0, on the boards selected by `punish_boards` (`puzzle`,
`curriculum`, `all`; default `all`) a learner ply whose position has a punishing
move and no label demonstration SHALL be drawn from
`(1 - punish_epsilon) * pi + punish_epsilon * uniform(punishing moves)`, sampled by
component, with the mixture's log-probability stored. The punishing moves are the rules
mates in one when any exist; otherwise the legal captures whose captured value minus the value of the
capturing piece when the destination square can be recaptured (pawn 1, knight 3,
bishop 3, rook 5, queen 9) is at least `punish_threshold` (default 3). Boards with a
label demonstration (puzzle key move, human line) SHALL keep `guide_epsilon`.
Pool-opponent plies SHALL be unaffected. `punish_epsilon` SHALL be in [0, 1);
`punish_threshold` SHALL be a positive integer. A ply played by the punisher SHALL
mark the episode as teacher-touched for the technique and finishing curricula. The
update summary SHALL report the number of learner plies with a punishing move on a
punish board and how many were played by the punisher.

#### Scenario: hung queen taken with probability punish_epsilon
- **WHEN** `punish_epsilon` = 0.5, the opponent has just left a queen attackable by a knight with no recapture, the network gives the capture 0.02 and there is no other punishing move
- **THEN** the behaviour probability of the capture is 0.51 and the stored log-probability is log(0.51)

#### Scenario: recapture cancels the gift
- **WHEN** a bishop can take a knight but a rook recaptures on that square
- **THEN** the net gain is 0 and the capture is not a punishing move

#### Scenario: label demonstration wins
- **WHEN** a finishing board still follows the human line and the human's next move is not a capture
- **THEN** the demonstration is the human's move under `guide_epsilon`, not a punishing move under `punish_epsilon`

#### Scenario: mate before material
- **WHEN** the side to move has both a mate in one and a free rook to take
- **THEN** the punishing moves are the mating moves only

#### Scenario: off by default
- **WHEN** `punish_epsilon` is absent or 0
- **THEN** behaviour is that of label-guided exploration alone and the summary reports no punish counts

### Requirement: Target-KL early stopping
When `target_kl` is set, before every pass over the batch after the first, the update SHALL
compute the mean approximate KL `mean(old_log_prob - new_log_prob)` over the whole batch's
clean samples (samples whose stored log-probability is the network's, not a behaviour
mixture's). If it exceeds `1.5 * target_kl`, no further passes SHALL be taken in this update.
The update summary SHALL report `mean_kl_stop` (1 for an update cut short, else 0, averaged)
and `mean_optimizer_steps`. `target_kl` SHALL be a positive number or null (off; default 0.02).

#### Scenario: guard fires
- **WHEN** ppo_epochs 4, ppo_minibatches 4, target_kl 0.02, and the whole-batch KL before pass 3 is 0.035
- **THEN** exactly 8 optimizer steps are taken (two passes) and kl_stop is 1

#### Scenario: guard silent
- **WHEN** the whole-batch KL before every pass stays at or below 0.03
- **THEN** all 16 steps are taken and kl_stop is 0

### Requirement: Training stop on prior alarm
When a prior match is evaluated and `stop_below_prior` is set, training SHALL stop once
`prior_score` has been below `stop_below_prior` at `stop_patience` consecutive evaluations.
On stopping, the models SHALL be restored to their weights at the most recent evaluation whose
`prior_score` was at or above the threshold (or the initial weights if none), and the log
SHALL record `alarm_stop` with the update number. Defaults: 0.5 and 2.

#### Scenario: alarm trips
- **WHEN** prior_score is 0.6, 0.35, 0.38 at evaluations 50, 150, 250
- **THEN** training stops after update 250 with the weights from update 50

#### Scenario: single dip
- **WHEN** prior_score is 0.6, 0.35, 0.55
- **THEN** training continues

### Requirement: Rehearsal loss on human positions
When `rehearsal_coef` is greater than 0 and a rehearsal sampler is supplied, every minibatch step
of the policy update SHALL draw `rehearsal_batch` human positions (observation, legal mask, human
move) from the rehearsal set and add `rehearsal_coef * mean(-log pi_theta(human move | position))`
to the loss, with `pi_theta` the masked softmax over legal moves. The update summary SHALL report
`mean_rehearsal_ce` (the unweighted mean cross-entropy) whenever a sampler is supplied.
`rehearsal_coef` SHALL be a non-negative number (default 0).

#### Scenario: one human position
- **WHEN** a human position has three legal moves, the policy gives them (0.7, 0.2, 0.1), the human played the second, and `rehearsal_coef` is 0.5
- **THEN** the minibatch loss gains 0.5 x (-ln 0.2) = 0.805 and one optimizer step raises the probability of the second move

#### Scenario: coefficient zero
- **WHEN** `rehearsal_coef` is 0
- **THEN** the loss and the optimizer steps are unchanged and `mean_rehearsal_ce` is null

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

### Requirement: Prior-KL penalty
When `prior_kl_coef` is greater than 0 and a frozen prior network is supplied, every minibatch
step of the policy update SHALL add `prior_kl_coef * mean_i KL(pi_theta(.|s_i) || pi_prior(.|s_i))`
to the loss, where both distributions are the masked softmax over the legal moves of `s_i` and
the mean runs over the minibatch. The prior SHALL receive no gradient. The update summary SHALL
report `mean_prior_kl` (the unweighted mean KL over the update's minibatches) whenever a prior is
supplied, including when `prior_kl_coef` is 0. `prior_kl_coef` SHALL be a non-negative number
(default 0).

#### Scenario: penalty pulls toward the prior
- **WHEN** a position has three legal moves, the policy gives them (0.7, 0.2, 0.1), the prior gives (0.2, 0.7, 0.1), `prior_kl_coef` is 0.1 and every advantage is 0
- **THEN** the minibatch loss includes 0.1 x 0.7 ln(0.7/0.2) + 0.2 ln(0.2/0.7) + 0.1 ln(0.1/0.1) = 0.1 x 0.6264 = 0.0626 (plus the unchanged value and entropy terms), and one optimizer step raises the policy's probability of the second move

#### Scenario: coefficient zero
- **WHEN** `prior_kl_coef` is 0 and a prior is supplied
- **THEN** the loss is unchanged and `mean_prior_kl` is still reported

#### Scenario: no prior
- **WHEN** no prior network is supplied
- **THEN** the update is unchanged and `mean_prior_kl` is null

### Requirement: Exploration noise on curriculum boards
When `explore_epsilon` > 0, moves on the selected boards (`explore_boards`:
`puzzle` = puzzle boards, `curriculum` = puzzle and finishing boards, `all` = every board) SHALL be drawn
from `(1 - explore_epsilon) * pi + explore_epsilon * Dir(explore_alpha)`, where
the Dirichlet sample is over the legal moves only. The network's probabilities,
logged entropy and evaluation SHALL be unaffected. `explore_epsilon` SHALL be in
[0, 1), `explore_alpha` > 0. The update summary SHALL report the share of
noisy-board moves whose network probability was below 0.05.

#### Scenario: off by default
- **WHEN** `explore_epsilon` is absent or 0
- **THEN** moves are drawn from pi and stored log-probabilities equal log pi(a)

#### Scenario: only legal moves receive noise
- **WHEN** a position has 3 legal moves out of 4674 actions
- **THEN** the behaviour distribution is zero on the other 4671 actions and sums to 1

#### Scenario: opening boards untouched
- **WHEN** `explore_boards` is `curriculum` and a board starts from the opening
- **THEN** that board's moves are drawn from pi

### Requirement: Label-guided exploration on curriculum boards
When `guide_epsilon` > 0, moves on the selected boards SHALL be drawn from
`(1 - guide_epsilon) * pi + guide_epsilon * uniform(demonstration)` whenever a
demonstration exists for the position, and from `pi` otherwise. The
demonstration SHALL be: on puzzle boards the puzzle's key moves (or the rules
mating moves), on finishing boards the human's next move while the game still
follows the human line, and on any board the rules mating moves when the side to
move has one. The stored log-probability SHALL be the mixture's. `guide_epsilon`
and `explore_epsilon` SHALL NOT both be positive. The summary SHALL report the
share of guided moves that were the demonstrated move.

#### Scenario: finishing board follows the line, then deviates
- **WHEN** a finishing board starts 4 plies before a human mate and the first two plies follow the human moves, then the defender deviates
- **THEN** the demonstration for plies one and two is the human's move, and afterwards it is empty unless a mate in one exists

#### Scenario: puzzle with one mating move
- **WHEN** guide_epsilon = 0.5, the network gives the mate 0.1 and there are 20 legal moves
- **THEN** the behaviour probability of the mate is 0.55 and the stored log-probability is log(0.55)
