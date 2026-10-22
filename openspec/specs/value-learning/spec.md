# value-learning Specification

## Purpose
Better value estimates for the shared policy-value network. The policy and value training can be separated into
phases (PPG), the value can be learned as a distribution over bins (HL-Gauss), and the value's quality is logged
on every run.

## Requirements

### Requirement: Off by default
With `ppg` false and `value_bins` 1, training, checkpoints and logs SHALL be unchanged, apart from the added
`mean_value_explained_variance` log field.

#### Scenario: defaults
- **WHEN** a run uses the default config
- **THEN** the value head has one output, no auxiliary phase runs, and every other log field is as before

### Requirement: Explained variance is logged
Each update SHALL compute, over the learner's batch, `mean_value_explained_variance` = 1 − Var(target − V_old) /
Var(target), and each log entry SHALL report its mean since the last entry.

#### Scenario: perfect and useless values
- **WHEN** a batch has targets (2, −2, 0, 0) and V_old equal to the targets
- **THEN** the explained variance is 1.0
- **AND WHEN** V_old is all 0 instead
- **THEN** it is 0.0

### Requirement: PPG policy phase
With `ppg` true, the value loss in every regular update SHALL reach only the value head's own parameters. The
shared trunk and the policy head SHALL receive gradient from the policy, entropy and rehearsal terms only.

#### Scenario: trunk untouched by the value loss
- **WHEN** a regular update's loss is only the value loss (policy, entropy and rehearsal weights set to 0)
- **THEN** after the step the trunk and policy-head weights are unchanged, and the value head's weights changed

### Requirement: PPG auxiliary phase
With `ppg` true, the learner's plies of each update (observation, legal mask, value target) SHALL be kept for the
last `ppg_interval` updates. After every `ppg_interval`-th update, an auxiliary phase SHALL:
- run `ppg_aux_epochs` epochs of `ppg_aux_minibatches` minibatches over the kept plies;
- minimise value loss (through all parameters) + `ppg_beta_clone` x KL(pi_start || pi_theta), where pi_start is
  the policy at the start of the phase;
- clear the kept plies afterwards.

Each log entry SHALL report `ppg_phases` so far, and for the last phase `ppg_value_loss` and `ppg_policy_kl`
(the mean KL(pi_start || pi_theta) over its final epoch).

#### Scenario: phase timing
- **WHEN** `ppg_interval` is 32 and training runs 100 updates
- **THEN** auxiliary phases run after updates 32, 64 and 96, and none after update 100

#### Scenario: the clone term holds the policy
- **WHEN** an auxiliary phase runs with `ppg_beta_clone` 1.0 on a batch whose value targets are all +2
- **THEN** the value on those positions rises toward +2, and `ppg_policy_kl` stays below 0.01

### Requirement: HL-Gauss value head
With `value_bins` = m > 1, the value head SHALL output m logits over equal-width bins spanning [`value_min`,
`value_max`]. The reported value SHALL be the expectation of the bin centres under the softmax of the logits.
The value loss SHALL be the cross-entropy between that softmax and the target distribution: the probability mass
a Gaussian N(target, sigma²) puts in each bin, with sigma = `value_sigma_ratio` x bin width, renormalised to the
range. Targets outside the range SHALL be clipped to it.

#### Scenario: a target on a bin centre
- **WHEN** m = 51 over [−2.2, 2.2] (bin width 0.0863), sigma ratio 0.75, and the target is 0.0
- **THEN** the target distribution is symmetric around the centre bin, the centre bin holds about 0.50 of the
  mass, and the mass lies essentially within ±3 bins

#### Scenario: expectation matches a certain prediction
- **WHEN** the logits put essentially all mass on the bin centred at +1.0 (± half a bin)
- **THEN** the reported value is within half a bin width of +1.0

### Requirement: Checkpoint compatibility and warm-up
A checkpoint SHALL load into a model whose bin count is read from its own weights. Starting a binned run from a
scalar-head checkpoint SHALL keep every weight except the value head's last layer, which SHALL be mapped
from the scalar layer so the starting value tracks the scalar value: bin i's logit = k c_i (w.h + b), c_i the bin
centre, k = 1 / mean(c²). (Owner's option 1, 2026-09-30: a random 51-output layer reached an explained variance of
only 0.007 after 5 updates in the smoke run.) With `value_warmup_updates` = W > 0, the first W updates SHALL train only the value head, with the
policy's outputs unchanged by those updates.

#### Scenario: scalar checkpoint into HL-Gauss
- **WHEN** a run with `value_bins` 51 starts from PLAIN2 (scalar head)
- **THEN** the trunk and policy head equal PLAIN2's, and the policy on any position is identical before the first
  update
- **AND** the starting value is within 0.05 of PLAIN2's value on positions where that value lies within ±0.5, and it
  ranks all positions in the same order

#### Scenario: warm-up leaves the policy alone
- **WHEN** `value_warmup_updates` is 20
- **THEN** after update 20 the policy's probabilities on a fixed position equal those at update 0, and from
  update 21 on normal updates run
