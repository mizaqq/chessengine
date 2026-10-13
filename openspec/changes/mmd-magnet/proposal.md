## Why

Self-play can circle instead of climbing. B128 laddered ~64 points above B64L on two seeds yet was level with it head to
head (0.51 over 800 games): progress against outside players that the lineage's own matches could not see. Magnetic
Mirror Descent (Sokota et al. 2023) is a PPO-like update for two-player zero-sum games. It adds a pull toward a "magnet"
policy that trails slowly behind the learner, and with that magnet it converges instead of cycling.

The owner chose game-theoretic self-play as the second of three new techniques (2026-10-13: "okay go b"). They agreed to
the recommendations ("y"): MMD with a moving magnet rather than R-NaD, the magnet's weights moving 2% toward the learner
per update, α starting at 0.05 and checked in a smoke run with the PPO clip and KL guard kept, the AUX64-style
experiment, and the exploitability test.

## What Changes

- **A magnet network:** a frozen copy of the learner at the start of the run. After every update its parameters move a
  fraction `mmd_magnet_rate` toward the learner's (Polyak averaging).
- **A magnet term in the PPO loss:** `mmd_alpha` × KL(π ‖ magnet) over legal moves, the reverse KL of MMD's eq. 10. It is
  computed like the existing prior KL, but against the magnet. Logged as `magnet_kl`.
- **Kept unchanged:** the PPO clip, the `target_kl` guard and the entropy bonus. MMD's (1/η)·KL(π, π_old) step term is
  not added, because PPO's clip and KL guard already bound the step from π_old.
- **Config:** `mmd_alpha` (default 0 = off, no magnet) and `mmd_magnet_rate` (default 0.02).
- **Experiment MMD64:** B64 + 600 at 64 boards. The control is B64L.
- **Exploitability test (`EXPLOIT`):**
  - for each target (MMD64 and B64L), a fresh learner starts as a copy of the target;
  - it trains 200 updates on 64 boards, all against the frozen target (no snapshots);
  - its score against the target after training measures how exploitable the target is. Lower means harder to exploit.
  - This mirrors the paper's DQN best-response test, as closely as our tools allow.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `policy-update`: an optional KL pull toward a slowly trailing magnet copy of the learner.

## Alternatives considered

- **R-NaD** (Perolat et al. 2022, https://arxiv.org/abs/2206.15378, §2.2): the reward becomes r − η·log(π/π_reg) for the
  player's own move and + η·log(π_opp/π_reg) for the opponent's. π_reg is reset to the converged policy each iteration.
  It needs a reward rewrite and special handling for pool opponents. DeepNash also relied on NeuRD and very large compute.
- **A fixed magnet: the human prior.** We already tried this as KLPRIOR and ZIEGLER (workshop 4) and rejected it. A
  fixed anchor pulls back toward weaker play. Sokota et al. (https://arxiv.org/abs/2206.05825, App. H.5) move the magnet
  so that it "slowly trails behind" the learner, and in their tabular games the moving magnet converged faster than
  annealing the regularisation.
- **A uniform magnet**, i.e. an entropy bonus, which is the paper's deep-RL setup (App. J). We already run an entropy
  bonus; the new element is the trailing magnet.
- **NFSP** (Heinrich & Silver 2016, https://arxiv.org/abs/1603.01121): an average policy learned by supervised learning
  beside a best response. It is built for imperfect information and needs a second network and a reservoir buffer.

## How we will know it worked

- **Strength:**
  - the ladder at seeds 0 and 1 vs B64L (1391 / 1414);
  - 400 games vs B64L and vs B64;
  - "worked" means a ladder mean more than B64L + 30 with head to head ≥ 0.50, or head to head ≥ 0.54.
- **Exploitability:** the fresh exploiter's score after 200 updates against MMD64 vs against B64L. "Less exploitable"
  means at least 0.05 lower.
- **Health:** `magnet_kl` (it should stay small and steady, not grow), entropy, KL, KL stops and grad norm against
  B64L. The smoke run must show entropy flat and KL stops rare at the chosen α. 15 updates is not enough to see a slow
  drift (the AUX64 lesson), so the run's own entropy curve is read at 100 and 200 updates as well.

Owner's prediction: _not asked (optional)._ Claude's expectation:
- MMD64 level with B64L on the ladder;
- slightly less exploitable (the exploiter's score a few points lower);
- entropy a little higher, since the magnet resists collapse.

Chess has a pure minimax solution, so the convergence theory's main payoff applies less than in Dark Hex or Stratego.

## What to understand

- Why self-play can cycle in two-player games, and what "exploitability" measures.
- MMD's two pulls: toward the previous policy (the step size, our PPO clip) and toward the magnet (the regulariser).
  Also why a moving magnet differs from the fixed prior anchor that failed.
- Reverse vs forward KL: KL(π ‖ magnet) is mode-seeking and penalises putting probability where the magnet has none.
- **Outside chess:** any learner trained against copies of itself or against adversaries, such as fraud detection vs
  fraudsters, pricing vs competitors or security red teams, can chase the latest opponent and forget older ones.
  Regularising toward a slow-moving average is a common cure.

## Impact

- `src/model/training.py`: the magnet copy and its Polyak step in `run_chess_training`, the magnet KL in `update_model`
  (reusing `prior_kl_to`), and the logs.
- `src/entrypoints/train.py`, `src/configs/train_default.yaml`: the `mmd_alpha` and `mmd_magnet_rate` keys.
- Tests in `tests/model/`. New driver `experiments/mmd/run.sh` with `SMOKE`, `MMD64` and `EXPLOIT`.
