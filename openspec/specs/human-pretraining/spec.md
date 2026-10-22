# human-pretraining Specification

## Purpose
TBD - created by archiving change human-pretraining. Update Purpose after archive.

## Requirements

### Requirement: Human-move dataset from Lichess games
The system SHALL build a dataset of (oriented observation, legal mask, human move
action id, outcome from the mover) from Lichess PGN games, keeping only games
where both players' ratings are at least the configured floor, sampling at most
a fixed number of positions per game, and splitting train and held-out by game.

#### Scenario: rating filter and per-game sampling
- **WHEN** a game has one player below the floor
- **THEN** none of its positions are used
- **WHEN** a kept game has 60 plies and the per-game limit is 8
- **THEN** at most 8 of its positions are stored, and they all land in the same split

### Requirement: Supervised pretraining checkpoint
The system SHALL train the policy head with cross-entropy on the human move over
legal moves and the value head with a small-weight squared error on the outcome,
report held-out top-1 accuracy, and save a checkpoint that `init_from` accepts.

#### Scenario: checkpoint continues into RL
- **WHEN** training runs with `init_from` set to the pretraining checkpoint directory
- **THEN** the network starts from the pretrained weights (shared layout)

### Requirement: Default pretraining is unchanged behaviour cloning
Without AWR options, pretraining SHALL minimise the mean of −log p(human move) + value_weight × (V − z)² over each
batch, exactly as before this change.

#### Scenario: Default run matches the old loss
- **WHEN** a batch of 2 positions has p(human move) = 0.5 and 0.25, V = 0 for both, z = +1 and −1, and value
  weight 0.01
- **THEN** the loss is (0.693 + 1.386) / 2 + 0.01 × 1 = 1.050

### Requirement: Initialise from a checkpoint
Pretraining SHALL accept an existing checkpoint to start from. The network's shape SHALL be read from the
checkpoint, and every weight SHALL be loaded before the first step.

#### Scenario: Fine-tuning starts from the prior's policy
- **WHEN** pretraining starts from `slhi4_256` and no step has run
- **THEN** the policy's probabilities on a fixed position equal the prior's

### Requirement: Value-only phase
A value-only phase SHALL train only the value head on (V − z)². The value head's input SHALL be detached from the
trunk, and the policy SHALL be bit-identical before and after the phase.

#### Scenario: The policy does not move
- **WHEN** 3 value-only steps run on a fixed batch
- **THEN** the policy probabilities on a fixed position are identical before and after, and V changes

### Requirement: Advantage-weighted move loss
With AWR on (beta given), the move loss SHALL be the mean over the batch of −w_i × log p(human move_i), where:
- raw_i = exp((z_i − V(s_i)) / beta);
- c_i = min(raw_i, omega_max);
- w_i = c_i / mean(c);
- V(s_i) is the network's own value at the position, with no gradient through the weight.

The value term SHALL stay value_weight × (V − z)².

#### Scenario: Two-move batch, beta 1
- **WHEN** z = (+1, −1), V = (0, 0), beta = 1 and omega_max = 20
- **THEN** raw = (2.718, 0.368), no weight is clipped, mean(c) = 1.543, and w = (1.762, 0.238)

#### Scenario: Clipping
- **WHEN** z = (+1, −1), V = (−1, 0), beta = 0.5 and omega_max = 20
- **THEN** raw = (54.6, 0.135), c = (20, 0.135), and w = (1.987, 0.013)

#### Scenario: Large beta approaches behaviour cloning
- **WHEN** beta = 1000 for any z and V in [−2, 2]
- **THEN** every w is within 0.01 of 1

### Requirement: Weight diagnostics in the log
With AWR on, each logged step SHALL report:
- the mean raw weight before normalisation;
- the fraction of clipped weights;
- the effective sample fraction (Σw)² / (N × Σw²).

Held-out evaluation SHALL report the value head's explained variance, 1 − Var(z − V) / Var(z).

#### Scenario: Effective sample fraction
- **WHEN** w = (1.762, 0.238)
- **THEN** the effective sample fraction is 4 / (2 × (3.105 + 0.057)) = 0.633

#### Scenario: Equal weights
- **WHEN** all weights are equal
- **THEN** the effective sample fraction is 1.0

### Requirement: Advantage from a frozen IQL critic
When given an IQL critic, the advantage-weighted move loss SHALL compute each position's weight from that critic,
which stays frozen during policy training:
- raw_i = exp(beta·(Q_target(s_i, a_i) − V(s_i)));
- c_i = min(raw_i, max_weight), with max_weight 100 by default;
- w_i = c_i / mean(c).

The critic SHALL NOT change during policy training. Without a critic, the existing behaviour (behaviour cloning, or
AWR with the game result) SHALL be unchanged.

#### Scenario: Two-move batch, beta 3
- **WHEN** Q_target − V = (0.2, −0.3) and beta = 3
- **THEN** raw = (1.822, 0.407), nothing is clipped, and w = (1.635, 0.365)

#### Scenario: Clip at 100
- **WHEN** Q_target − V = (2.0, 0.0) and beta = 3
- **THEN** raw = (403.4, 1.0), c = (100, 1.0), and w = (1.980, 0.020)

#### Scenario: The critic is frozen
- **WHEN** 3 policy-extraction steps run
- **THEN** every critic parameter is unchanged
