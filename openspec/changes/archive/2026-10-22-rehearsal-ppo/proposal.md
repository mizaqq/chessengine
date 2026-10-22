## Why

Measured on 6,000 held-out human positions (experiments/anchor/fixed_drift.json, 2026-09-22),
every RL arm from slhi2_256 loses human-move accuracy monotonically: 0.481 -> 0.431 after 50
updates, ~0.42 at 100, ~0.38 at 200, ~0.37 by 350-500, where every prior alarm fired. Fifty PPO
updates erase twice what the second month of data added. The KL anchors (loss form KLPRIOR,
reward form ZIEGLER / ZD) did not slow this: they measured the KL on the learner's own positions,
so nothing pulled on the positions the prior was trained on. InstructGPT (Ouyang et al. 2022,
section 3.5, fetched) met the same "performance regressions" after RL and found that "mixing in
pretraining updates performs better than the simpler solution of increasing the KL coefficient",
which "never fully recovers". Owner (2026-09-22): "ok continue".

## What Changes

- **Rehearsal loss in the PPO update** (`rehearsal_coef`, default 0 = off): every minibatch step
  also draws `rehearsal_batch` human positions from `rehearsal_file` and adds
  `rehearsal_coef * CE(human move)` — the supervised loss the prior was trained with (masked
  softmax, -log p(human move)) — to the loss. Reported as `mean_rehearsal_ce`.
- **Fixed-set human evaluation** (`human_eval_file`, `human_eval_positions`, default 6000; 0 =
  off): the periodic evaluation reports `human_top1` (top-1 agreement with the human move) and
  `human_kl_prior` (exact KL to the frozen `opponent_prior`) on a fixed subset of held-out human
  positions. This is the forgetting dial.
- **Experiment** `experiments/rehearsal/run_rehearse.sh`: arm REHEARSE, `rehearsal_coef 0.5`,
  rehearsal file = 400k-row subset of the 5.7M training positions (never the eval set),
  otherwise LONG256X's recipe, 600 guarded updates; then evals, ladder, 200-game matrix.

## Capabilities

### New Capabilities
- (none)

### Modified Capabilities
- `policy-update`: rehearsal term in the minibatch loss and its diagnostic.
- `puzzle-evaluation`: fixed-set human-move evaluation keys in the periodic evaluation.

## Alternatives considered

- **Larger KL coefficient to the prior** (Ziegler 2019; our KLPRIOR/ZIEGLER/ZD). Tried at two
  forms and three doses today; none protected human top-1, and Ouyang et al. report the same
  ("increasing the KL coefficient leads to significant decreases in validation reward and never
  fully recovers on DROP and SQuAD").
- **KL to the prior on human positions instead of CE on human moves** (a distillation form of
  rehearsal; Kickstarting's cross-entropy to the teacher). Equivalent target where the prior is
  right, but the CE to the human move is the loss the prior was trained with and needs no extra
  forward pass of the prior. Chosen: CE.
- **Stop RL at ~50 updates** (ZD's kept weights beat the prior 0.64 with the least forgetting).
  A valid recipe, but it caps RL at what 50 updates can give; rehearsal is the attempt to keep
  learning past that.
- **Separate value trunk / PPG** (Cobbe 2021). Probe VC01 (value_coef 0.1) did not change the
  drift; not the lever.

## How we will know it worked

Dials per evaluation: `human_top1` (prior 0.481; unanchored arms 0.43 at 50, 0.38 at 200),
`human_kl_prior`, `prior_score` (alarm), game entropy, `mean_rehearsal_ce`. After the run: the
Stockfish ladder (prior 965, DECAY 998 on 400 games) and the 200-game matrix.
Success: human_top1 >= 0.46 at 600, prior_score >= 0.5 throughout (no alarm), ladder >= DECAY.
Owner's prediction: (to be filled in chat).
Claude's prediction: alarm later than 450 or never; human_top1 above 0.46 at 600; ladder at or
above DECAY. Risk: the rehearsal term dominates and the arm stays a copy of the prior (head-to-head
~0.5, no RL gain) — visible as prior_score ~0.5 with human_top1 ~0.48.

## What to understand

- Why a KL measured on your own trajectories cannot protect knowledge about states you no
  longer visit (catastrophic forgetting is off-policy).
- What PPO-ptx does and why InstructGPT needed a pretraining-mix coefficient of 27.8.
- How to read `human_top1` against `prior_score`: forgetting vs. losing.
