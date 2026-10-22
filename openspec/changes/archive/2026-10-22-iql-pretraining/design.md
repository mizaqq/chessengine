## Context

From change awr-pretraining:
- `scripts/pretrain_human.py` has `--init-from`, `--value-only` and AWR weights normalised to mean 1.
- VFIT is slhi4_256 with a fitted value head (explained variance 0.084).
- BC1 (1225) and AWR1 (1248) are 1 epoch from VFIT at lr 1e-4, seed 0, on `human_hi4_train.npz` (11.4M positions
  sampled 8 per game).

`scripts/prepare_games.py` samples positions per game, so there are no consecutive pairs. `ChessPolicyProbs` has a
4,674-way policy head and a scalar value head on one trunk. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**
- An IQL critic that sees only moves humans played, with a two-player TD target.
- Policy extraction that differs from AWR1 only in where the advantage comes from.

**Non-Goals:**
- Online fine-tuning with IQL (the paper's §5.3).
- Separate Q and V networks. They share a critic trunk; the critic is separate from the policy.
- Changing RL training.

## Decisions

1. **Data** (`prepare_games.py --whole-games`):
   - Same streaming and Elo filter (≥ 2000), one month (2026-07), up to about 12M positions (about 150k games).
   - Every ply is kept, with `game` (int32), `ply` (int16) and `last` (bool). Held-out rows also store `fen` and
     `uci`.
   - Moves that fail to encode are dropped. The successor check (same game, ply + 1) then turns the gap into "no
     successor".
   - The critic needs no legal masks: Q is read only at the move played. Masks are still written, for uniformity.
2. **Critic network:**
   - Built as `ChessPolicyProbs`, loaded from VFIT. `policy_head`'s last Linear is re-initialised with zero weights and
     bias, so Q starts at 0 instead of at the prior's logits (scale about ±10).
   - Q(s, ·) = the raw output of `policy_head` (no mask, no softmax). V(s) = the value head.
   - Reading them calls the submodules directly, so `ChessPolicyProbs.forward` is unchanged.
   - Alternative: a new Q head module. Rejected, because reusing the class keeps checkpoints loadable by
     `load_models`.
3. **Critic step**, on batches of rows that have a successor or are terminal:
   - Forward the online critic on s, giving Q(s,a) and V(s).
   - Under no_grad: the online V on s' (successor rows) and the target Q_target(s,a).
   - Losses: `L_Q = mean((r + γ·(1 − last)·(−V(s')) − Q(s,a))²)` and `L_V = mean(|τ − 1(u<0)|·u²)` with
     `u = Q_target(s,a) − V(s)`, summed. Then one Adam step and the Polyak update.
   - The paper alternates V and Q steps. Summing the two in one step on a shared trunk is equivalent in expectation;
     recorded as a deviation.
   - γ = 0.99, matching RL.
4. **Policy extraction** (`pretrain_human.py --iql-critic DIR --iql-beta 3 --iql-max-weight 100`):
   - The critic's target network is loaded and frozen (eval, requires_grad False).
   - Per batch: `adv = Q_target(s,a) − V(s)`, then the AWR weight path with exp(β·adv), the clip and the normalisation.
     It reuses `awr_weights` with beta = 1/β.
   - The same diagnostics are logged.
5. **Diagnostic** (`scripts/iql_diagnose.py`):
   - Runs over held-out rows and uses `blunder_audit.classify(fen, san)`, with SAN converted from the stored UCI.
   - Reports the fields in the spec.
   - It is capped at 20k held-out positions, since classify is about 1 ms.
6. **Driver** `experiments/offline-rl/run_iql.sh` (under `caffeinate -i`):
   - prepare (if missing);
   - C7, then IQL7;
   - C9, then IQL9;
   - diagnostics for C7 and C9 (and VFIT as a reference: its policy-head Q is meaningless, so V only);
   - ladders for IQL7 and IQL9;
   - 400 games per pairing between BC1, AWR1, IQL7 and IQL9.

Hyperparameters:
- **τ** (0.7 and 0.9): the expectile of Q over the moves humans played.
  - At 0.5, V is the average human move (SARSA), and Q − V is "better than the average human here".
  - As τ → 1, V approaches the best human move (Q-learning restricted to the data), and almost every move gets a
    negative advantage. That is sharper, and more sensitive to one lucky Q.
- **β** (3, the paper's MuJoCo value): the inverse temperature on Q − V.
  - At 0, every weight is 1, which is behaviour cloning.
  - Large values copy only the argmax-advantage moves, giving a tiny effective sample.
- **max weight** (100, the paper's clip): it caps a single outlier's pull. At 1 it would cancel every positive
  advantage.
- **α** (0.005, the paper's value): the Polyak rate.
  - At 1, the target equals the online critic: fast, and the bootstrap chases itself.
  - Near 0, the target is frozen at its start (Q = 0), and V learns nothing from Q.
- **γ** (0.99): the discount of the bootstrap. At 1 there is no discount, the same as RL's terminal-only return.
  Lower values make the critic short-sighted (γ^40 ≈ 0.67 at 0.99).
- **Critic length:** 1 epoch over about 12M transitions at batch 256 and lr 3e-4 (the paper's rate), about 47k steps.

## Risks / Trade-offs

- **[Bootstrapping from a weak start]** Q starts at 0, and V at VFIT's near-constant. → The target network and α make
  the bootstrap move slowly. The TD loss and the diagnostic show whether it learned anything.
- **[One month, about 150k games, smaller than the 1.4M games behind AWR1's data]** The critic may generalise worse. →
  The diagnostic's explained variance is measured on held-out games. A larger set is a follow-up if the critic looks
  data-limited.
- **[τ 0.9 is over-optimistic for both sides in a two-player game]** → The two-player flip keeps the target bounded,
  in [−1, 1] by construction. Both τ values are run, so the comparison shows it.
- **[Q head initialised to zero]** All moves start equal, so early advantages are about −V(s). → The critic trains a
  full epoch before any policy use.
- **[Time, about 13 h]** → Data preparation runs on CPU while the GPU is free. Everything runs under `caffeinate -i`.

## Migration Plan

All options are new and off by default. The critic checkpoints are ordinary `ChessPolicyProbs` files (their policy
head means Q), stored only under `experiments/offline-rl/C*/`. They are never used as players.
