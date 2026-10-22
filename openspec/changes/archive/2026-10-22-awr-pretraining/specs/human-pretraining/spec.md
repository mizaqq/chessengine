## Purpose

Supervised pretraining and fine-tuning of the policy-value network on human games. It covers plain behaviour
cloning and its offline-RL variant, advantage-weighted regression (AWR).

## ADDED Requirements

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
