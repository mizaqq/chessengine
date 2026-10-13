## ADDED Requirements

### Requirement: Opponent-reply auxiliary loss
With `reply_aux_coef` > 0, each PPO minibatch step SHALL add `reply_aux_coef` × the mean cross-entropy of the reply
head over the minibatch's rows that have a reply target.

A learner ply on board b at step t SHALL have a reply target when the game does not end at step t and step t + 1
exists in the rollout. The target SHALL be the action played at step t + 1 on board b (by any player), and the
cross-entropy SHALL be taken over that step's legal-move mask. The prediction SHALL use the learner's observation at
step t (before its move). Rows without a target SHALL contribute nothing.

With the reply loss on, the reply head's gradient SHALL be clipped on its own (at the same `grad_clip`), and the
global clip and the logged `grad_norm` SHALL cover every other parameter, so the head's own gradients do not shrink
the PPO step.

#### Scenario: Which plies get a target
- **WHEN** a 3-step rollout on one board has the learner at steps 0 and 2, the opponent playing action 7 at step 1,
  and the game not ending
- **THEN** the step-0 ply has reply target 7 with step 1's mask, and the step-2 ply has no target (no step 3 in the
  rollout)

#### Scenario: Game end
- **WHEN** the learner's move at step t ends the game
- **THEN** that ply has no reply target

#### Scenario: Loss size
- **WHEN** a fresh (zero) reply head predicts a reply with 20 legal moves and `reply_aux_coef` = 0.15
- **THEN** the added loss for that row is 0.15 × ln 20 ≈ 0.449

#### Scenario: Off by default
- **WHEN** `reply_aux_coef` = 0
- **THEN** no reply head is built and the update is unchanged

### Requirement: Reply diagnostics
With the reply loss on, each update SHALL log:
- `reply_ce`: the mean reply cross-entropy;
- `reply_top1`: the share of rows where the reply head's highest legal logit is the actual reply;
- `reply_grad_ratio`: on the update's first minibatch, the norm of the gradient of `reply_aux_coef` × reply
  cross-entropy over the shared trunk divided by the norm of the gradient of the rest of the loss over the same
  parameters.

#### Scenario: Logged fields
- **WHEN** an update with `reply_aux_coef` 0.15 runs
- **THEN** the log contains `reply_ce`, `reply_top1` and `reply_grad_ratio`
