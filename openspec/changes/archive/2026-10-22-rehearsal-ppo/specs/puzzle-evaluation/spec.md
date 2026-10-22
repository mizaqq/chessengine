## ADDED Requirements

### Requirement: Fixed-set human-move evaluation
When `human_eval_file` is set and `human_eval_positions` is greater than 0, the periodic
evaluation SHALL report `human_top1`, the fraction of a fixed random subset of
`human_eval_positions` positions from that file on which the network's most probable legal move
is the human move, and, when `opponent_prior` is set, `human_kl_prior`, the mean exact
KL(pi_theta || pi_prior) over legal moves on the same positions. The subset SHALL be the same at
every evaluation and SHALL be drawn from the evaluation file, never from the rehearsal file.

#### Scenario: the prior evaluates itself
- **WHEN** the network is the frozen prior
- **THEN** `human_kl_prior` is 0 and `human_top1` equals the prior's held-out top-1 on that subset (0.48 for slhi2_256)

#### Scenario: forgetting
- **WHEN** the network's human_top1 falls from 0.48 to 0.43 while prior_score stays above 0.5
- **THEN** the log shows the loss of human knowledge before the head-to-head match does
