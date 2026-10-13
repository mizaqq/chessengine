## Context

- `update_model` already supports a frozen reference policy: `prior_model` and `prior_kl_coef` add
  `coef × prior_kl_to(probs, prior, obs, mask)`, which is the exact KL(π ‖ prior) over legal moves. The magnet uses the
  same function with a different model.
- `scripts/iql_critic.py` has `polyak(target, online, alpha)` over parameters.
- The networks run BatchNorm in eval mode with frozen statistics (`bn_refresh: false`). The magnet copies the learner's
  buffers at the start, and they never change in either network, so Polyak over parameters is enough.
- Pool boards already support a fixed opponent (`opponent_prior`) with `opponent_pool_size` 0 (no snapshots), and they log
  `pool_score`, the learner's score against the pool. That is the exploitability test's dial.

## Goals / Non-Goals

**Goals:**
- The magnet term exactly as specified, off by default, with no effect when off.
- A smoke-checked α.
- MMD64 against B64L, and the exploitability test for both.

**Non-Goals:**
- MMD's explicit (1/η)·KL(π, π_old) term. PPO's clip and `target_kl` already play the stepsize role.
- Annealing α or η over time (the paper's deep schedule). A constant α is used.
- R-NaD, and NFSP-style average policies.

## Decisions

- **The magnet is a deep copy of the learner** made after the init-from load, on the same device, in eval mode, with
  `requires_grad` False. It is updated after the optimizer step(s) and the SIL update of each update, by
  `polyak(magnet, learner, mmd_magnet_rate)`.
- **The KL is passed into `update_model`** as `magnet_model` / `magnet_coef`, alongside the prior term. It reuses
  `prior_kl_to`, and is logged as `magnet_kl` (a sample-weighted mean over the update's minibatches).
- **`mmd_alpha`** sets how hard the learner is pulled toward the trailing magnet.
  - At 0 it is plain PPO.
  - Too large, and the learner is held near the magnet, which itself only moves 2% per update toward the learner. The
    net effect is a slower, smoother policy, like a big fixed anchor. That failed in workshop 4, though there the anchor
    was the weak prior.
  - Too small, and nothing changes.
  - It starts at 0.05, Sokota et al.'s deep-RL α (App. J, η_t = α_t = 0.05·sqrt(10M/t)).
  - The smoke run checks entropy, KL stops and `magnet_kl`. If KL stops fire every update or entropy moves more than
    10% in 15 updates, α is halved once.
- **`mmd_magnet_rate`** sets how fast the magnet follows.
  - At 1 the magnet is the current learner and the term is 0.
  - Near 0 it is a fixed anchor (the start, B64).
  - 0.02 gives a trail of about 50 updates. The paper's 0.05 was per tabular iteration, so it does not translate to
    our updates.
- **Exploitability test (`EXPLOIT target`):** a run with
  - `init_from` = target and `opponent_prior` = target;
  - `opponent_pool_size` 0;
  - `num_envs` 64 with `opponent_pool_boards` 64 and no puzzle, finishing or mid-game boards;
  - rehearsal 0, λ 0.95, the same PPO settings, and 200 updates.

  The score is the mean `pool_score` over the last 50 updates. The exploiter starts equal to the target (score about
  0.5), and its rise above 0.5 is the exploitable margin. This is not a true best response (one RL run of 200 updates);
  it is a like-for-like comparison of two targets.

## Risks / Trade-offs

- **Chess is perfect-information,** so the convergence argument's payoff is smaller than in the paper's games. A null
  result is likely, and it would itself be informative.
- **A slow drift may only show late,** as with the AUX64 lesson. Entropy and `magnet_kl` are read at 100 and 200
  updates, not only in the smoke run.
- **The exploitability test is noisy:** one run per target, a score over about 50 updates × ~60 games. Differences under
  0.05 are not read.
- **Cost:** one extra forward of the magnet per minibatch (about +15% per update), and two 200-update exploit runs
  (about 2 h).
