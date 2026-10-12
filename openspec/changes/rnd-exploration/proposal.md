## Why

Every RL run narrows: game entropy falls (0.20 → 0.15 in B64, → 0.10 in VT4), and self-play revisits a shrinking
set of positions. Random Network Distillation (Burda et al. 2018) adds a small reward for reaching positions the agent
has not been trained on. It is the last search-free, model-free technique on the owner's queue. The owner chose to
test it despite Claude's stated low expectation (2026-10-09: "lets try it out").

## What Changes

- **New `src/training/rnd.py`:**
  - a frozen, randomly initialised target CNN and a trainable predictor CNN (position → 64 numbers);
  - positions are standardised (running mean and std per input, clipped to [−5, 5]) for these two networks only;
  - the bonus is the predictor's squared error, divided by a running std of the discounted intrinsic returns
    (gamma_I 0.99), as in the paper;
  - after each update the predictor trains on a random 25% of the update's learner positions.
- **The bonus per learner move** = `rnd_coef` × (normalised novelty of the position the move created). That is the
  next board state, or none if the move ended the game. It is added to the per-ply reward term GAE already reads
  (`step.penalty`). Puzzle boards get no bonus, and neither do opponent plies.
- **Log fields:** `rnd_bonus_mean` (normalised novelty per learner move), `rnd_reward_per_game` (bonus reward per
  finished game), `rnd_loss`, and `distinct_positions` (the share of distinct learner positions in the rollout).
- **Config:** `rnd_coef` (0 = off, the default), `rnd_predictor_fraction` 0.25 and `rnd_lr` 1e-4.
- **Experiment RND64:** R0 + 600 with B64's layout (64 boards) and `rnd_coef` 0.5. The coefficient changed from 0.01
  after the smoke run: with the paper's return normalisation, 0.01 gave only 0.003-0.02 per game, falling. 0.5 gives about
  0.4 per game at the start, fading as positions become familiar (owner: "go with a"). It is compared with B64.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `reward-shaping`: an optional novelty bonus per learner move, from random network distillation.

## Alternatives considered

- **Forward-dynamics curiosity** (prediction error of the next state; discussed as the "noisy-TV" failure in Burda et
  al. 2018, https://arxiv.org/abs/1810.12894). It is attracted to stochastic transitions. RND's target "can be chosen to
  be deterministic and inside the model-class of the predictor".
- **Two value heads, V = V_E + V_I** (the paper's best setting): it needs a second value output and its own returns.
  It is deferred unless one head shows promise.
- **A larger entropy bonus** (PPO's entropy term; Schulman et al. 2017, https://arxiv.org/abs/1707.06347): it spreads
  probability over moves in every position, not toward unseen positions. It is the existing knob (arm ENT0 earlier).

## How we will know it worked

- **Strength:** the ladder vs B64 (1401), and 400 games RND64 vs B64.
- **Exploration:**
  - entropy over the run vs B64 (0.18 → 0.15);
  - `distinct_positions` (B64 baseline from a 5-update replay of its settings);
  - `rnd_reward_per_game`: it should stay at about 0.4 or below so the result still dominates.
- **Side effects:** the gift audit's material gifts per 100 moves, and human_top1.
- **"RND helps":** ≥ 0.54 vs B64 over 400 games, or a ladder above B64's with non-overlapping CIs.

Owner's prediction: _not asked (optional)._ Claude's stated expectation: small or zero effect, possibly slightly
negative (novel is not good in chess).

## What to understand

- Why prediction error against a fixed random network measures novelty, and why it fades as a position becomes
  familiar.
- The noisy-TV problem, and why a deterministic target avoids it.
- Why the bonus must be normalised and kept small relative to the game result.
- **Outside chess:** exploration bonuses in recommendation (showing items users have not seen), and their failure mode,
  novelty for its own sake.

## Impact

- New `src/training/rnd.py`. `src/model/training.py` computes the bonus after collection, trains the predictor after
  each update, and logs the fields.
- `src/entrypoints/train.py` and `train_default.yaml` get the keys, off by default.
- Tests in `tests/training/test_rnd.py`. New driver `experiments/rnd/run.sh`.
