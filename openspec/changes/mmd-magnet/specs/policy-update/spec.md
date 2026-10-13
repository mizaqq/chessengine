## ADDED Requirements

### Requirement: Moving magnet regulariser
With `mmd_alpha` > 0 (shared network only), the system SHALL keep a magnet network. It starts as an exact copy of the
learner and gets no gradient. After every update, each magnet parameter SHALL become
(1 − `mmd_magnet_rate`) × magnet + `mmd_magnet_rate` × learner.

Every PPO minibatch step SHALL add `mmd_alpha` × the mean over rows of KL(π_learner ‖ π_magnet), with both
distributions restricted to the row's legal moves. A move the learner gives probability 0 SHALL contribute 0.

#### Scenario: Penalty size
- **WHEN** a row has two legal moves, the learner gives them (0.8, 0.2), the magnet (0.5, 0.5) and `mmd_alpha` = 0.05
- **THEN** the KL is 0.8·ln(1.6) + 0.2·ln(0.4) ≈ 0.193 and the added loss is ≈ 0.0096

#### Scenario: Magnet step
- **WHEN** a magnet parameter is 1.0, the learner's is 2.0 after an update and `mmd_magnet_rate` = 0.02
- **THEN** the magnet parameter becomes 1.02

#### Scenario: Start of the run
- **WHEN** the first update's first minibatch is computed
- **THEN** the magnet equals the learner, and the magnet KL is 0

#### Scenario: Off by default
- **WHEN** `mmd_alpha` = 0
- **THEN** no magnet is built and the update is unchanged

### Requirement: Magnet diagnostics
With the magnet on, each update SHALL log `magnet_kl`, the mean unweighted KL(π_learner ‖ π_magnet) over the update's
minibatches.

#### Scenario: Logged field
- **WHEN** an update with `mmd_alpha` 0.05 runs
- **THEN** the log contains `magnet_kl` as a number ≥ 0
