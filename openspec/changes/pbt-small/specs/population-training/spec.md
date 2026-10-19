## ADDED Requirements

### Requirement: Exploit by truncation with a noise guard
After each round's fitness scores, the system SHALL rank the members. When the lowest score is at least `min_gap`
(default 0.05) below the highest, the lowest member SHALL copy the highest member's weights, optimizer state and
settings. Otherwise no member copies. Ties for lowest or highest SHALL be broken by member index (lowest index).

#### Scenario: Copy
- **WHEN** the scores are (0.42, 0.55, 0.48, 0.50) and `min_gap` = 0.05
- **THEN** member 0 copies member 1

#### Scenario: Gap too small
- **WHEN** the scores are (0.48, 0.52, 0.50, 0.49) and `min_gap` = 0.05
- **THEN** no member copies

### Requirement: Explore by perturbation
After a member copies, each of its evolved settings SHALL be multiplied independently by 0.8 or 1.2, chosen at random
with equal probability from the orchestrator's seeded generator. Members that did not copy SHALL keep their settings.

#### Scenario: Perturbed copy
- **WHEN** member 0 copies a member with `learning_rate` 1e-4, `entropy_coef` 0.01 and `mmd_alpha` 0.05
- **THEN** each of member 0's three settings is either 0.8× or 1.2× the copied value

### Requirement: Segments and control
Each member SHALL train in segments of `segment_updates` (default 50), each one starting from that member's latest
checkpoint and optimizer state. In the control arm the same starting settings and segments SHALL be used with no exploit
or explore. Every round SHALL be logged in `pbt_log.json` with each member's settings, its fitness score (PBT arm), and
the copy event if any.

#### Scenario: Reproducible start
- **WHEN** the PBT and control arms are started with the same seed
- **THEN** their members' starting settings are identical
