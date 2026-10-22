## ADDED Requirements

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
