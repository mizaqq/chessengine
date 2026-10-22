## ADDED Requirements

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
