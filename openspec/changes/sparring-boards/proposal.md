## Why

Every loss against Stockfish contains a one-move gift, and CONTROL600 plays gifts at about 7 per 100 plies.
The three probes of 2026-09-29 (`experiments/probe-attacks/outcome.md`) found the following:
- The trunk sees current hanging pieces (AUC 0.99).
- Gifts are the policy's preferred moves (63% argmax), not sampling slips.
- Against the lenient pool opponents, the recipe's advantage does not tell gift moves from safe moves (effect
  size +0.01; two gifts in three get a positive advantage).
- Against Stockfish 1320, where the learner scores 0.34, gifts are charged (effect size −0.14).

The owner's hypothesis is that the training opponents do not take advantage of the learner's mistakes. A
slightly stronger opponent on a few boards should make a gift cost the game. The owner accepted Stockfish as a
training opponent (2026-09-29, "stockfish against is fine"). The learner stays search-free.

## What Changes

- New board role **sparring boards**: `sparring_boards` boards placed right after the pool boards. There the
  opponent's move comes from a UCI engine at a fixed limited strength (`sparring_elo`, default 1320, the engine
  floor) with a fixed think time (`sparring_movetime`, default 0.02 s, as on the ladder).
- The learner's colour is drawn per game. Only the learner's plies are trained, as on pool boards. Engine moves
  are never used as labels or targets.
- New training log fields: `sparring_games`, `sparring_score`.
- `sparring_boards: 0` (the default) leaves training exactly as today.
- Experiment, in the order the owner chose:
  - **SPAR**: DATA4_256 + 600 updates, 3 sparring boards (taken from the pool: pool 5 → 2, uniform, size 4).
  - **PLAIN**: DATA4_256 + 600 with the same layout minus sparring (pool 5). It runs **only if SPAR shows an
    increase**, to verify the increase comes from sparring and not from more updates.

- **Follow-up agreed 2026-09-29 (owner: "make the stockfish better everytime some threshold we meet"),
  conditional on SPAR beating PLAIN:** adaptive engine strength (automatic curriculum learning, Portelas et al.
  2020, https://arxiv.org/abs/2003.04664). +50 Elo when the learner scores >= 0.55 over its last 200 sparring
  games (±0.035 noise), window cleared after each raise, never lowered (the floor is 1320). SPAR's rolling score
  stayed 0.39-0.49 over 600 updates, so the rule matters only in a longer run: **LONG_SPAR** = SPAR + 1,500 to
  2,100 updates, comparable with CONTROL600 (1251 at 2,100).

## Capabilities

### New Capabilities
- `sparring-opponent`: training boards whose opponent is a strength-limited engine; what is trained, what is
  logged, and the off switch.

### Modified Capabilities
<!-- none: pool boards keep their requirements; sparring boards take indices after them -->

## Alternatives considered

- **Punish gifts harder with a rules referee** on pool boards (arm REFEREE 2026-09-23, change `punish-gifts`,
  after Bansal et al. 2018, "Emergent Complexity via Multi-Agent Competition", https://arxiv.org/abs/1710.03748).
  Tested: the gift rate went from 7.3 to 6.8 (noise). The referee takes the piece but then plays like the prior
  and cannot convert, so the game is still won.
- **Prioritised fictitious self-play** over past snapshots (Vinyals et al. 2019, AlphaStar, Nature: FSP 1143 <
  pFSP 1273). Tested (PFSP_NOBN): it added nothing over plain continuation, because all members share one
  lineage and one style.
- **Lower GAE lambda** so the value drop charges the gift move on the spot (Schulman et al. 2016, GAE,
  https://arxiv.org/abs/1506.02438). Measured by the value-drop probe: the effect size moves only from +0.01 to
  −0.03 at lambda 0.9. The value head is calibrated to lenient opponents, so it barely drops after a gift.
- **Per-move gift auxiliary head** (after Wu 2019, KataGo ownership target, https://arxiv.org/abs/1902.10565).
  Not chosen: its labels use a one-ply rules look-ahead, at the edge of the search-free rule.
- **Chosen: an exploiting opponent.** AlphaStar's league gained most from agents that exploit the main agent's
  weaknesses (Vinyals et al. 2019: pFSP+SP 1540, + main exploiters 1693, + league exploiters 1824). Our stand-in
  exploiter is Stockfish at its lowest limited level (UCI_Elo 1320 = CCRL blitz ~1320, Stockfish `src/search.h`
  Skill), about 70 Elo above the learner's ladder.

## How we will know it worked

Measured on SPAR against its start DATA4_256 (and against PLAIN if PLAIN runs):
- **Gift rate against Stockfish 1320** with `scripts/probe_gift_moves.py`, 100 games per colour, same tool for
  start and end. DATA4_256 is measured first as the baseline.
- **Gift advantage signal on the lenient opponent** (`--opponent prior`): the share of gift moves with a positive
  advantage (CONTROL600: 67%). This checks that the value head has learned that gifts cost games.
- **Head to head** SPAR vs DATA4_256, 200 games. If PLAIN runs, SPAR vs PLAIN, 200 games, is the verdict.
- **400-game ladder** as supporting evidence only (training against the ruler's engine may flatter it). The
  start is 1206 (1169-1234).
- Health: `sparring_score` over the run, the prior alarm, KL, grad norm, human_top1.

"Increase" (the trigger for PLAIN) means that SPAR's gift rate is at least 1 per 100 plies below DATA4_256's on
the same probe (about 4 sd at 11k plies), or that its ladder rises more than the ~+80 per 600 updates that plain
continuation has given so far.

Owner's prediction: declined (2026-09-29: "that's why I run the experiment"). _Owner may add one here._

## What to understand

- Why a lenient opponent gives zero learning signal against a mistake it does not exploit: the advantage is
  outcome minus forecast, and the outcome does not change.
- Why the value head is calibrated to its opponents, and why that makes a lower lambda weak here.
- An exploiter opponent (AlphaStar) versus a pool of past selves: style diversity versus strength diversity.
- Why training against the evaluation engine weakens the evaluation (Goodhart), and why the head-to-head
  becomes the verdict.

## Impact

- `src/model/training.py`: the rollout gains an engine-opponent branch next to the pool branch.
- `src/entrypoints/train.py`: config resolution, board layout checks, engine lifecycle.
- `src/configs/train_default.yaml`: three new keys, off by default.
- A new module for the sparring boards, with tests.
- Needs a `stockfish` binary on PATH (already used by the ladder). Sync envs only.
- Training time: about +2 s per update (~+20 min over 600).
