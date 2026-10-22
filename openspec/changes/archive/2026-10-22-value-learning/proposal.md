## Why

Every advantage PPO uses is "outcome minus V", so V's quality sets how much signal each move gets. The
calibration check of 2026-09-30 (`experiments/probe-attacks/calibration_PLAIN2_prior.txt`) found:
- V is only loosely tied to the actual return: correlation 0.48.
- V is shifted against the prior: its mean is +0.15 against an actual +0.64.
- It does reflect correctly that gifts barely change results against lenient opponents.

The owner chose value learning as the next RL lever (2026-09-30: "hl-gauss/ppg"; then "following
recommendations"). Two established methods target it. Claude's stated expectation: better V numbers, a small
strength effect, and no gift fix, since the calibration check says V already reflects what these games teach.

## What Changes

- **PPG, single-network variant** (`ppg: true`, off by default):
  - In the policy phase (every update), the value loss's gradient stops at the shared trunk, so it trains only
    the value head.
  - Every `ppg_interval` (32) updates, an auxiliary phase runs `ppg_aux_epochs` (6) epochs with
    `ppg_aux_minibatches` (16) minibatches over the stored learner plies of the last `ppg_interval` rollouts. It
    minimises value loss through all parameters + `ppg_beta_clone` (1.0) x KL(pi_before_phase || pi_theta).
- **HL-Gauss value head** (`value_bins`, default 1 = today's scalar head):
  - With 51 bins the head outputs logits over bins spanning [`value_min`, `value_max`] = [−2.2, +2.2].
  - It is trained with cross-entropy against a Gaussian (sigma = `value_sigma_ratio` 0.75 bin widths) centred on
    the target. V = the expectation over bins.
  - Loading a scalar-head checkpoint into a binned model keeps every weight except the head's last layer, which
    starts fresh.
  - `value_warmup_updates` (20): the first updates train the value head only, and the policy does not move.
- **New log field** `mean_value_explained_variance` = 1 − Var(target − V_old) / Var(target) on the learner's batch,
  for every run.
- New script `scripts/value_calibration.py`: the calibration check as a reusable tool over a
  `probe_gift_moves --dump` file.
- **BREAKING (checkpoints)**: a binned checkpoint's value head has 51 outputs. `architecture_of` reads the bin
  count from the weights, so old and new checkpoints both load.
- Experiment, in the owner's order:
  - **PPG**: PLAIN2 + 600 with PPG on.
  - **HLG**: PLAIN2 + 600 with the HL-Gauss head (20 warm-up updates, no PPG).
  - **PLAIN3**: PLAIN2 + 600 plain, as the control, which runs only if an arm shows an increase.

## Capabilities

### New Capabilities
- `value-learning`: PPG phases on a shared network, the HL-Gauss value head and its checkpoint compatibility, the
  value warm-up, and the explained-variance log.

### Modified Capabilities
<!-- none: with ppg false and value_bins 1 every existing requirement holds unchanged -->

## Alternatives considered

- **Keep MSE regression and raise the value weight.** AlphaZero-style scalar MSE is today's head. "Stop
  Regressing" (Farebrother et al. 2024, https://arxiv.org/abs/2403.03950) reports that classification losses
  "mitigate issues inherent to value-based RL, such as noisy targets and non-stationarity", and that "HL-Gauss
  closes the performance gap with ... AlphaZero with 400 MCTS simulations" on chess puzzles (70% of the gap).
- **A WDL head** (lc0, https://lczero.org/blog/2020/04/wdl-head/). It is a 3-bin special case. Our discounted
  returns are continuous (gamma^k x R), so HL-Gauss bins fit better. lc0 gives no Elo figure for it.
- **PPG with two networks** (Cobbe et al. 2021, https://arxiv.org/abs/2009.04416). It doubles the parameters.
  The paper's single-network variant "performs almost as well as PPG with a dual network architecture", so we
  take that one.
- **An opponent-aware value head** (the calibration check's side finding). Not chosen now. Record it as a
  follow-up.
- **More sparring boards** (the only opponent that charged gifts, effect −0.14). Not chosen: the owner picked
  value learning.

## How we will know it worked

- **Value quality** (each arm vs PLAIN2):
  - `mean_value_explained_variance` over the run;
  - the calibration check against the prior: the correlation of V with the actual return (PLAIN2 0.48) and the
    mean gap (PLAIN2 +0.15 vs +0.64).
- **Strength:** 200 games head to head against PLAIN2, and against PLAIN3 if it runs (the verdict). The 400-game
  ladder, where PLAIN2 is at 1318 (1287-1347).
- **Gifts:** `probe_gift_moves` against Stockfish and the prior, the same as the last two changes.
- Health: KL, grad norm, human_top1, prior alarm, and the policy's KL during the auxiliary phases (the clone
  term's job is to keep it small).
- **"Increase" (triggers PLAIN3):** head to head against PLAIN2 >= 0.56 (plain +600 gave 0.52), or ladder more
  than +45 over PLAIN2 (what plain +600 gave).

Owner's prediction: _not asked (optional)._ Claude's expectation, above: value metrics up, strength roughly
flat, gifts unchanged.

## What to understand

- Why V's quality limits every advantage, and what explained variance measures.
- What PPG separates (policy and value interference in a shared trunk) and why the clone term is needed in the
  auxiliary phase.
- Why regression on noisy targets underperforms classification (HL-Gauss) and what the Gaussian smoothing adds
  over one-hot bins.
- Where this appears outside chess: forecasting as a distribution instead of a point (demand, risk), and
  separating representation learning from the decision head.

## Impact

- `src/model/chess_model.py`: value bins, expectation, logits, and a detach option in forward.
- `src/model/checkpoints.py`: reads the bin count, and loads a scalar head into a binned model.
- `src/model/training.py`: the value loss (MSE or HL-Gauss CE), the detach, the PPG buffer and auxiliary phase,
  the warm-up, and explained variance.
- `src/entrypoints/train.py`, `src/configs/train_default.yaml`: new keys, off by default.
- New `scripts/value_calibration.py`, with tests.
- Speed: PPG adds one auxiliary phase per 32 updates (6 epochs over about 30k plies, about 1-2 min). HLG adds
  nothing noticeable.
