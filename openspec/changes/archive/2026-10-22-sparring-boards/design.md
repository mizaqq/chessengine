## Context

The rollout loop in `src/model/training.py` already handles boards where the learner does not move for both
sides. On pool boards, `PoolBoards.learner_mask(players)` marks the learner's plies. The frozen member's move is
sampled in a separate branch, its rows are left out of the batch, and games are scored by `add_pool_result` when
they end. The recipe runs sync environments (`env_type: sync`). Each `OpenSpielEnv` exposes a FEN
(`state.to_string()`) and maps UCI moves to action ids (`actions_for_uci`). The ladder already drives Stockfish
through python-chess (`chess.engine.SimpleEngine`, `UCI_LimitStrength`, `UCI_Elo`). See proposal.md for why.

## Goals / Non-Goals

**Goals:**
- An engine-opponent board role that reuses the pool's learner-mask and result bookkeeping.
- Off by default, with bit-for-bit unchanged behaviour when off.

**Non-Goals:**
- An adaptive engine strength. It is fixed per run; adapt later if `sparring_score` climbs past ~0.6.
- Async environment support.
- Using engine moves or evaluations as targets.

## Decisions

1. **One class `SparringBoards` beside `PoolBoards`** (`src/training/sparring.py`). It exposes the same interface
   the rollout already uses: `board_ids`, `learner_mask(players)`, `learner_colour(i)`, `redraw(done_ids)`, and a
   new `engine_actions(envs, players) -> {board: action}`. It owns one engine process (python-chess
   `SimpleEngine`) and closes it at the end of training.
   - Alternative: fold sparring into `PoolBoards` as a pool "member" that is an engine. Rejected. Pool members are
     sampled, snapshotted and PFSP-weighted, and an engine member would need exceptions in each of those.
2. **The learner mask is the AND of both masks.** A board is the learner's to move unless the pool or the sparring
   boards say otherwise. The existing loop over `models[model_id]` then trains exactly the learner's rows.
3. **Engine rows get neutral bookkeeping** (`old_log_prob` 0, `old_value` 0, `entropy` 0), as pool rows would if
   they were ever read. They are excluded before the batch, by the same mask that excludes pool rows.
4. **The FEN goes through python-chess.** `chess.Board(env.env.get_state.to_string())` feeds `engine.play(board,
   Limit(time=sparring_movetime))`, and the reply is mapped back with `actions_for_uci`. If the engine's move has no
   action id, the code raises, as in `blunder_audit_engine`.
5. **Scoring reuses the pool's end-of-game path.** When a sparring board's game ends, the learner's score from its
   colour goes to a new `metrics.add_sparring_result(score)`, and `redraw` draws a new colour.

Hyperparameters:
- `sparring_boards` (int, default 0) is the number of boards where the learner meets the engine.
  - At 0, nothing changes.
  - At high values, most games come from a stronger opponent. The learner loses most of them, and the advantage
    loses contrast (every game ends −1). The pool anchor also thins out as its boards are taken.
  - 3 of 16 keeps about a fifth of the games.
- `sparring_elo` (int, default 1320) is the engine's limited strength, clamped to [1320, 3190] by the engine.
  - Near the learner's level (~1250), games are close and mistakes decide them, which gives the strongest
    contrast.
  - Far above, the learner loses almost every game and learns little. The engine floor of 1320 is 70 Elo above
    the learner, so the learner scores ~0.3.
- `sparring_movetime` (float, default 0.02) is the engine's think time per move.
  - Higher makes the engine slightly stronger within its limit, at +N x movetime per update.
  - 0.02 matches the ladder, so the measured 0.34 score applies.

## Risks / Trade-offs

- [The ladder uses the same engine, so gains may be engine-specific] → Head to head against DATA4_256 (and against
  PLAIN) is the verdict, and the gift probe against the prior measures the effect on a non-engine opponent.
- [The learner scores ~0.3, so sparring games are mostly −1 and may add value-head bias] → Watch `sparring_score`
  and the value loss. The other 13 boards keep the mix.
- [The pool shrinks from 5 boards to 2, so the prior anchor is weaker] → The prior alarm (`stop_below_prior 0.5`)
  and rehearsal stay on. human_top1 is watched.
- [The engine process dies mid-run] → The error propagates and the run stops with its last checkpoint (fail loud,
  no silent fallback to self-play).
- [Speed] → About 3 boards x ~32 engine plies x 20 ms ≈ 2 s per update.

## Migration Plan

This is a new key, off by default, and old configs run unchanged. SPAR is launched from a driver script under
`experiments/sparring/`. PLAIN uses the same driver with `sparring_boards=0 opponent_pool_boards=5`, and only
after SPAR shows an increase (see proposal).
