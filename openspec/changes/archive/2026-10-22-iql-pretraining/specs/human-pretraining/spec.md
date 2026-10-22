## ADDED Requirements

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
