## ADDED Requirements

### Requirement: Novelty bonus from random network distillation
With `rnd_coef` > 0 the system SHALL keep two networks on standardised positions:
- a target network, randomly initialised and never trained;
- a predictor network.

The novelty of a position SHALL be the mean squared difference between their outputs, divided by a running standard
deviation of the per-board discounted sums of novelty (gamma_I = 0.99).

For every learner move on a non-puzzle board, the reward term SHALL gain `rnd_coef` × the novelty of the position the
move created: the next board state, or the rollout's final state for the last step. A move that ends the game SHALL get
0. Opponent moves and puzzle boards SHALL get 0.

#### Scenario: Bonus size
- **WHEN** `rnd_coef` = 0.01 and a learner move creates a position with normalised novelty 2.0
- **THEN** that move's reward term gains 0.02

#### Scenario: Game-ending move
- **WHEN** a learner move ends the game
- **THEN** its bonus is 0

#### Scenario: Off by default
- **WHEN** `rnd_coef` = 0
- **THEN** no RND network is built and rewards are unchanged

### Requirement: Novelty fades with training
After each update, the predictor SHALL train on a random `rnd_predictor_fraction` of that update's learner positions.
The target SHALL NOT change.

#### Scenario: A repeated position becomes familiar
- **WHEN** the predictor trains 50 times on one fixed set of positions
- **THEN** their raw error falls below half its starting value, the target's parameters are unchanged, and a fresh
  random position's error stays above that of the trained positions

### Requirement: Exploration diagnostics
With RND on, each update SHALL log:
- `rnd_bonus_mean`: the mean normalised novelty over learner moves;
- `rnd_reward_per_game`: the total bonus reward divided by the games finished in the rollout;
- `rnd_loss`: the predictor's training loss.

Every run SHALL log `distinct_positions`: the number of distinct learner positions in the rollout divided by the number
of learner positions.

#### Scenario: Logged fields
- **WHEN** an update with `rnd_coef` 0.01 runs
- **THEN** the log contains `rnd_bonus_mean`, `rnd_reward_per_game`, `rnd_loss` and `distinct_positions`
