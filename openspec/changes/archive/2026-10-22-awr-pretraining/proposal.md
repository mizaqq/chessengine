## Why

The human prior learns by plain behaviour cloning: every human move counts the same, whether its game was won or
lost. Each doubling of the data has been the steepest lever in the project (about +175 Elo), and the prior
(`slhi4_256`, ladder 1140) still plays far below the 2000+ players it copies. Offline RL uses the game results
already stored with every position (`z`) to weight good moves up and bad moves down, without new games, search or
engine labels.

The owner asked to test the remaining RL techniques on chess one by one (2026-10-05: "we can test all of them, i
should learn them one by one"; "I want to test all of it on chess if its appropraite"). The queue is AWR → IQL →
V-trace → RND. The owner agreed to option A with beta 1 and 0.5 and a value fit first ("okay go on").

## What Changes

- `scripts/pretrain_human.py` gains:
  - **Init from a checkpoint.** It fine-tunes an existing prior instead of a fresh network.
  - **A value-only phase.** Only the value head trains; the policy is unchanged.
  - **AWR weighting of the move loss** (`--awr-beta`, `--awr-max-weight`, default off = today's behaviour cloning):
    - the weight is w = min(exp((z − V(s)) / beta), omega_max);
    - V is the network's value at the position, taken with no gradient;
    - the weights are normalised to mean 1 per batch.
  - **New log fields:** mean raw weight, clip fraction, the effective sample fraction (Σw)²/(N·Σw²), and the value
    head's explained variance on held-out positions.
- The experiment, all arms starting from the same value-fitted copy of `slhi4_256` (VFIT):
  - **VFIT:** `slhi4_256` with a value-head-only fit (0.25 epoch).
  - **BC1:** VFIT + 1 epoch of plain behaviour cloning on the four-month data. This is the control.
  - **AWR1:** VFIT + 1 epoch of AWR with beta 1.
  - **AWR05:** VFIT + 1 epoch of AWR with beta 0.5.
  - All arms use the same learning rate (1e-4) and the same data order.

## Capabilities

### New Capabilities
- `human-pretraining`: supervised pretraining and fine-tuning on human games:
  - behaviour cloning;
  - initialising from a checkpoint;
  - a value-only phase;
  - advantage-weighted move loss with weight clipping and per-batch normalisation;
  - the weight diagnostics in the log.

### Modified Capabilities
<!-- none: RL training is unchanged -->

## Alternatives considered

- **Plain behaviour cloning, i.e. more epochs of today's loss** (AlphaGo's supervised stage, Silver et al. 2016,
  https://www.nature.com/articles/nature16961). This is the control arm (BC1). Without it, any AWR gain could just
  be "one more epoch".
- **IQL** (Kostrikov et al. 2021, https://arxiv.org/abs/2110.06169): expectile value regression so the method
  "never needs to evaluate actions outside of the dataset, but still enables the learned policy to improve
  substantially over the best behavior in the data". Its policy extraction is the same advantage weighting, so it
  builds on this change. It is queued second.
- **Reward-weighted regression, i.e. weight by z alone with no V**: AWR's own baseline (Peng et al. 2019,
  https://arxiv.org/abs/1910.00177, which compares it to "standard RWR weights exp(1/β R)"). If V turns out
  uninformative (explained variance near 0), AWR is effectively this.
- **AWR pretraining from scratch** on the four months. That costs 2.7 h per arm for 2 epochs, and it is the full-scale
  version of this test. It runs only if fine-tuning shows a gain.

## How we will know it worked

- **Strength (the verdict):**
  - the 400-game ladder for VFIT, BC1, AWR1 and AWR05 (`slhi4_256` laddered 1140, 1097-1177);
  - 400 games head to head between each pair of BC1, AWR1 and AWR05.
- **What AWR trades:**
  - held-out top-1 and cross-entropy on human moves (AWR should copy less faithfully than BC1);
  - the weight diagnostics: clip fraction and effective sample fraction (a low fraction means few positions drive
    the update).
- **Value fit:** VFIT's explained variance on held-out positions. If it is near 0, the advantage is z minus a
  constant.
- **"AWR helps":** an AWR arm beats BC1 at ≥ 0.54 over 400 games, or its ladder is above BC1's with non-overlapping
  CIs. If so, a follow-up runs the RL recipe from it vs from BC1.

Owner's prediction: _not asked (optional)._ Claude's expectation: AWR1 slightly above BC1, AWR05 noisier; the gain
is limited because z is a whole-game label.

## What to understand

- What makes offline RL different from behaviour cloning: the same data, but each move is weighted by how much
  better than expected its outcome was.
- Why V is subtracted (the advantage) and what beta does at its extremes: large means behaviour cloning, small means
  "copy only the best move".
- Why the weights are clipped and normalised, and what the effective sample fraction says.
- Why "imitate the winner" can beat the data's average, and why a whole-game label limits it (credit assignment).
- Where this applies outside chess: learning from logged decisions with outcomes (pricing, credit, treatment),
  without running new experiments.

## Impact

- `scripts/pretrain_human.py`: new options, all off by default. The default run is unchanged.
- New tests in `tests/scripts/` or `tests/model/`.
- New driver `experiments/offline-rl/run.sh`. Time: VFIT about 20 min, then about 1.4 h per arm (1 epoch on 11.4M
  positions at 256 filters), then ladders and matches. GPU, run after B64L.
