# reward-shaping

## Purpose

Defines how each model's per-move reward is formed from material potentials and
terminal outcomes in a self-play rollout, and how that shaping is configured.

## Requirements

### Requirement: Environment reports material balance
Each environment step SHALL report the material balance of the returned position
from white's perspective using piece values queen 9, rook 5, bishop 3, knight 3,
pawn 1, king 0, and SHALL NOT report a per-step material difference.

#### Scenario: initial position
- **WHEN** an environment is reset
- **THEN** the reported material is 0

#### Scenario: after a capture
- **WHEN** white captures a black knight and no other material changes
- **THEN** the reported material is 3

### Requirement: Shaped reward per own move
For a model, the reward credited to its move at position `s` SHALL be
`shaping_scale * (gamma * Phi(s') - Phi(s))` where `Phi` is the reported material
converted to the model's perspective (negated for black) and `s'` is the next
position in the rollout where the model is to move. Discounting SHALL be applied
once per own move as before.

#### Scenario: capture and recapture nets to zero for the first mover
- **WHEN** white to move at material 0 captures (material becomes 3), black to move
  recaptures (material becomes 0), white is to move again, gamma 1.0 and scale 1.0
- **THEN** white's shaped reward for the capture is 0 - 0 = 0 and black's shaped
  reward for the recapture is (0) - (-3) = 3

#### Scenario: discounted potential
- **WHEN** white to move at material 2, next white decision at material 5, gamma 0.9,
  scale 1.0
- **THEN** white's shaped reward is 0.9 * 5 - 2 = 2.5

#### Scenario: scale applies to the shaping only
- **WHEN** the same transition is used with scale 0.5
- **THEN** the shaped reward is 1.25 and any terminal reward is unchanged

### Requirement: Terminal position has zero potential
When a step is `done`, the potential of the position after it SHALL be 0 for both
models, so the last own move before a game end receives `-shaping_scale * Phi(s)`
plus the model's terminal reward. Potentials from a later game SHALL NOT be used.

#### Scenario: mating while ahead
- **WHEN** white to move at material 9 delivers checkmate, white terminal reward 2,
  gamma 1.0, scale 1.0, bootstrap 5
- **THEN** white's return at that move is (0 - 9) + 2 = -7 and the bootstrap has no
  effect

#### Scenario: opponent mates
- **WHEN** white moves at material 0, black then captures a rook and mates (`done`),
  white terminal reward -2, gamma 1.0, followed by a new game
- **THEN** white's return at its move is (0 - 0) + (-2) = -2 regardless of the new
  game's material

#### Scenario: shaping sums to zero over a complete game
- **WHEN** a complete game is played from material 0 to a terminal position with
  any sequence of captures, gamma 1.0
- **THEN** the sum of a model's shaped rewards over its moves is 0 and its return
  from the first move equals its terminal reward

### Requirement: Window truncation uses the last observed position
When the rollout ends before a model's next own move and no game end occurred, the
potential of the final observed position SHALL be used as `Phi(s')` for that model's
last own move, and the value bootstrap SHALL apply as before.

#### Scenario: window ends on the opponent's turn
- **WHEN** white's last move in the window is from material 1, the window ends with
  black to move at material -2, bootstrap for white is 4, gamma 1.0
- **THEN** white's return at its last move is (-2 - 1) + 4 = 1

### Requirement: Shaping is configurable
The system SHALL read `shaping` (`potential` default, or `none`) and `shaping_scale`
(default 0.2, must be >= 0) from the training config and SHALL reject other
`shaping` values with an error listing the accepted ones.

#### Scenario: outcome only
- **WHEN** `shaping: none`
- **THEN** every shaped reward is 0 and returns consist of discounted terminal
  rewards and bootstraps only

#### Scenario: invalid shaping value
- **WHEN** `shaping: material_diff`
- **THEN** training refuses to start and the error lists `potential` and `none`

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

### Requirement: Prior-KL reward penalty
When `prior_kl_beta` is greater than 0 and a frozen prior network is supplied, every ply taken
by the learner SHALL receive the additional reward `-prior_kl_beta * (log pi(a|s) - log
pi_prior(a|s))` for the move `a` it took, where both probabilities are the masked softmax over
legal moves of `s`. Plies taken by pool opponents SHALL receive 0. The term SHALL enter the
returns and GAE advantages exactly as a per-step reward (before discounting). The training
summary SHALL report `mean_prior_logratio`, the mean of `log pi(a|s) - log pi_prior(a|s)` over
penalised plies. `prior_kl_beta` SHALL be a non-negative number (default 0).

#### Scenario: taken move the prior dislikes
- **WHEN** the learner plays a move with probability 0.5 that the prior gives 0.1, and `prior_kl_beta` is 0.05
- **THEN** that ply's reward term is -0.05 x (ln 0.5 - ln 0.1) = -0.0805

#### Scenario: taken move the prior prefers
- **WHEN** the learner plays a move with probability 0.1 that the prior gives 0.5
- **THEN** the term is +0.0805 (the penalty can reward moves toward the prior)

#### Scenario: single own step in GAE
- **WHEN** one white step with value 0, gamma 1, lambda 1, bootstrap 0, shaping off and penalty -0.3
- **THEN** the advantage and the value target are both -0.3
