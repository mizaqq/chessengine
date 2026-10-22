# sparring-opponent Specification

## Purpose
Some game boards can pit the learner against a strength-limited chess engine that exploits its mistakes, so
that a gift costs the game. The learner never searches, and the engine's moves are never training targets.

## Requirements

### Requirement: Sparring board layout
With `sparring_boards` = S > 0, the S game boards immediately after the pool boards SHALL be sparring boards.
Puzzle, finishing and pool boards keep their positions and roles, and the boards after the sparring boards keep
theirs. Sparring boards SHALL start their games the same way the board at that index would without sparring
(mid-game start or opening). Training SHALL refuse to start when the puzzle, finishing, pool and sparring boards
together exceed `num_envs`, when the shared network is off, or when the environment type is not `sync`.

#### Scenario: layout with the SPAR settings
- **WHEN** `num_envs` 16, 3 puzzle boards, 4 finishing boards, `opponent_pool_boards` 2 and `sparring_boards` 3
- **THEN** boards 0-2 are puzzle boards, 3-6 finishing, 7-8 pool, 9-11 sparring, and 12-15 keep their role

#### Scenario: too many boards
- **WHEN** `num_envs` 16, 3 puzzle, 4 finishing, 5 pool and `sparring_boards` 5
- **THEN** training stops before the first rollout with an error naming the board counts

#### Scenario: sparring off
- **WHEN** `sparring_boards` is 0
- **THEN** no engine is started, and rollouts, batches and logs are the same as before this change

### Requirement: Engine opponent moves
When a sparring board's side to move is not the learner, the move SHALL be the engine's choice for the current
position. The engine plays with its strength limit on at `sparring_elo` (clamped to the engine's supported range)
and a think time of `sparring_movetime` seconds per move. The move SHALL be played on that board only, and it
SHALL be a legal move of the position.

#### Scenario: engine replies on its turn
- **WHEN** the learner has White on sparring board 9 and has just played 1.e4
- **THEN** board 9's next ply is the engine's reply for the position after 1.e4, and no other board's ply changes

#### Scenario: Elo outside the range
- **WHEN** `sparring_elo` is 1000 and the engine's lowest limited strength is 1320
- **THEN** the engine plays at 1320, and the run records the value actually used

### Requirement: Only the learner is trained on sparring boards
Plies chosen by the engine SHALL NOT enter the training batch, SHALL NOT be used as targets for any loss, and
SHALL NOT be used by self-imitation. The learner's plies on sparring boards SHALL enter the batch like its plies
on pool boards: from the learner's perspective, with the game result as the terminal reward.

#### Scenario: Fool's mate on a sparring board
- **WHEN** the learner has White and the game is 1.f3 (learner) e5 (engine) 2.g4 (learner) Qh4# (engine)
- **THEN** exactly the 2 learner plies enter the batch, and the last of them gets the loss reward (`terminal_rewards.loss`, −2 in the recipe)

### Requirement: Learner colour per game
When a sparring board starts a game, it SHALL draw the learner's colour uniformly at random. The colour SHALL hold
until that game ends.

#### Scenario: a new game after a finished one
- **WHEN** a sparring board's game ends
- **THEN** a new learner colour is drawn for the next game on that board, and other boards are unaffected

### Requirement: Sparring results are logged
Each training log entry SHALL report `sparring_games`, the number of sparring games finished since the last
entry, and `sparring_score`, the learner's mean score in them (win 1, draw 0.5, loss 0).

#### Scenario: three finished games
- **WHEN** between two log entries the learner won one sparring game, drew one and lost one
- **THEN** the entry reports `sparring_games` 3 and `sparring_score` 0.5

### Requirement: Adaptive engine strength
With `sparring_raise_score` set (> 0), the engine's limited strength SHALL rise by `sparring_raise_step` Elo
whenever the learner's mean score over the last `sparring_window` finished sparring games is at least
`sparring_raise_score`. After a raise, the window SHALL be cleared, so the next raise needs a full new window
of games at the new strength. The strength SHALL NOT exceed the engine's highest limited level, and SHALL never
be lowered. Each log entry SHALL report the current `sparring_elo`. With `sparring_raise_score` 0 (the default),
the strength stays fixed.

#### Scenario: a raise after a full window
- **WHEN** the window is 200, the threshold 0.55, the step 50, the engine at 1320, and the last 200 sparring
  games score 0.56
- **THEN** the engine plays at 1370 from the next move on, and the window starts again empty

#### Scenario: not enough games yet
- **WHEN** the same settings apply and only 150 games have finished since the last raise, scoring 0.70
- **THEN** the engine stays at its current strength
