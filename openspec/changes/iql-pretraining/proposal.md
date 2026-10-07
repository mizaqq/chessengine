## Why

AWR on the human games gave a small edge (AWR1 vs BC1 0.55 over 400 games) that did not survive RL. Its weight compared
a whole-game result with a value that explained only 8% of results (explained variance 0.084), so it acted as "copy the
winners' moves more". IQL learns how good each move was from consecutive positions, passing credit back one move at a
time, instead of from the final result.

The owner chose IQL as the next technique in the learning queue (2026-10-07: "Lets go with B", over learning-rate
annealing, "not RL based", and B128, "too slow"). The owner agreed to a separate critic, both tau values, beta 3 and the
gift diagnostic ("yes").

## What Changes

- **Whole-game data.** `scripts/prepare_games.py --whole-games` keeps every ply of each game, in order, with `game`,
  `ply` and `last` arrays, so consecutive rows form transitions (s, a, s'). The held-out split also stores each
  position's FEN and the move, for the gift diagnostic.
- **IQL critic** (new `scripts/iql_critic.py`):
  - A network with the prior's shape, initialised from VFIT. The policy head's final layer is re-initialised and read as
    Q(s, ·): raw outputs, one per move. The value head is V(s).
  - Loss: Q(s,a) is regressed onto r + gamma·(−V(s')), where the minus sign is the two-player flip because s' is
    seen from the opponent's side. On a game's last move the target is just r. V is fitted with the expectile loss
    |tau − 1(u<0)|·u² on u = Q_target(s,a) − V(s).
  - Q_target is a slow copy updated by Polyak averaging (alpha 0.005).
  - Two critics are trained: tau 0.7 and tau 0.9.
- **IQL policy extraction** (`scripts/pretrain_human.py --iql-critic DIR --iql-beta 3`): the AWR loss from change
  awr-pretraining, with weight min(exp(beta·(Q_target(s,a) − V(s))), 100) from the frozen critic, normalised to
  mean 1 per batch.
- **Diagnostic** `scripts/iql_diagnose.py`: on held-out games, Q − V of human moves that are gifts by
  `blunder_audit.classify`, compared with safe moves, plus V's explained variance against the game result.
- **Experiment:** critics C7 and C9, then IQL7 and IQL9 (VFIT + 1 epoch, lr 1e-4, seed 0, the same 11.4M positions as
  BC1 and AWR1). Each gets a 400-game ladder, and every pair among BC1, AWR1, IQL7 and IQL9 plays 400 games.

## Capabilities

### New Capabilities
- `offline-critic`: whole-game transition data and the IQL critic (two-player TD target, expectile value, target
  network) with its diagnostics.

### Modified Capabilities
- `human-pretraining`: the advantage-weighted move loss can take its advantage from a frozen IQL critic.
  (`human-pretraining` is introduced by change awr-pretraining, which is not yet archived. This delta adds to it.)

## Alternatives considered

- **AWR with the game result** (Peng et al. 2019, https://arxiv.org/abs/1910.00177): already done (change
  awr-pretraining). It is the baseline arm, AWR1.
- **IQL as in the paper** (Kostrikov et al. 2021, https://arxiv.org/abs/2110.06169): separate Q and V networks.
  - Here Q and V share one critic trunk. The critic is still separate from the policy network. Sharing the trunk halves
    the cost.
  - The paper's V loss "only utilize[s] actions from the dataset", and so does ours.
- **CQL** (Kumar et al. 2020, https://arxiv.org/abs/2006.04779; not read in this session, cited from the IQL paper's
  related work): it penalises Q on actions outside the data. It needs Q for every legal move each step, and it is more
  complex. IQL was chosen in conversation.
- **A shared trunk for critic and policy:** rejected because of the interference the value-learning change saw.

## How we will know it worked

- **Critic quality:**
  - V's explained variance against the game result on held-out games (VFIT got 0.084);
  - mean Q − V of gift moves vs safe moves on held-out games (a critic that has learned mistakes gives gifts clearly
    negative values);
  - the TD loss over training.
- **Weights:** clip fraction and effective sample fraction per arm (AWR1 had 0.66).
- **Strength (the verdict):**
  - a 400-game ladder per arm (BC1 1225, AWR1 1248);
  - 400 games per pairing between BC1, AWR1, IQL7 and IQL9.
  - "IQL helps" means an IQL arm scores ≥ 0.54 vs AWR1, or ladders above it with non-overlapping CIs.
- **Follow-up:** if IQL helps, the RL recipe runs from the best IQL arm (as in task 2.3 of awr-pretraining).

Owner's prediction: _not asked (optional)._ Claude's expectation:
- the critic's V explains more than 0.084;
- gifts get clearly negative Q − V;
- IQL beats AWR1 modestly, with tau 0.9 sharper and riskier.

## What to understand

- **TD vs Monte Carlo targets:** why r + gamma·V(s') assigns credit move by move, and what it costs (bias from a
  wrong V).
- **The expectile:** what tau does at 0.5, at 0.7 and as tau → 1 (SARSA → Q-learning). Why the paper estimates it only
  over actions in the data (no out-of-distribution moves).
- **The two-player sign flip** in the target, and what "both sides play their better human moves" means.
- **Why a target network** (Polyak averaging) stabilises bootstrapped targets.
- **Outside chess:** learning a decision rule from logged decisions in a sequential process (credit, maintenance,
  treatment plans), where you can only trust actions someone actually took.

## Impact

- `scripts/prepare_games.py`: new `--whole-games` mode. The default is unchanged.
- New `scripts/iql_critic.py` and `scripts/iql_diagnose.py`. `scripts/pretrain_human.py` gains the IQL options.
- New data: `data/games/human_whole_{train,eval}.npz` (about 12M transitions from about 150k games of one 2026
  month, ≥ 2000 Elo).
- **Time:**
  - data about 2 h on CPU, which can run while the GPU is idle;
  - each critic about 2.5 h;
  - each policy about 2 h;
  - evaluations about 2 h.
  - About 13 h in all, under `caffeinate -i`.
