# start-positions Specification

## Purpose
Lets training games begin from supplied positions instead of the opening, so that
episodes can start close to a terminal reward (reverse curriculum by start state).

## Requirements

### Requirement: Reset from a given position
An environment SHALL accept an optional FEN on reset and start the game from that
position, with the side to move, legal moves, observation and material all taken
from that position. Without a FEN the game SHALL start from the standard opening.

#### Scenario: rook mate position
- **WHEN** an environment is reset with FEN `6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1`
- **THEN** the side to move is white, the reported material is 5, and among the
  legal moves exactly one (Ra8) ends the game as a white win

#### Scenario: no FEN
- **WHEN** an environment is reset without a FEN
- **THEN** the position is the standard opening with material 0 and white to move

### Requirement: Puzzle boards during training
A vectorized environment SHALL take a number of puzzle boards. Those boards SHALL
start every episode, including after automatic reset, from a training puzzle drawn
by a seeded sampler; the remaining boards SHALL start from the opening. The sampler
SHALL be deterministic for a given seed. (Revised 2026-09-16: mixing by reset was
replaced by assignment by board because a one-ply puzzle episode next to a 200-ply
game left about one percent of plies on puzzles.)

#### Scenario: two of four boards
- **WHEN** 4 boards are created with 2 puzzle boards
- **THEN** boards 0 and 1 start from puzzle positions and boards 2 and 3 from the
  opening (material 0)

#### Scenario: no puzzle boards
- **WHEN** 0 puzzle boards are requested
- **THEN** every board starts from the opening, identical to the behaviour before
  this change

#### Scenario: same seed, same starts
- **WHEN** two samplers are built with the same seed and puzzle set
- **THEN** they return the same sequence of positions

### Requirement: One-move puzzle episodes
A puzzle board SHALL start from the sampled puzzle position and end after the side to move at the start (the mover) has
made `mate_in` moves, or earlier when the game ends. For `mate_in` 1 this is the mover's first move. For `mate_in > 1`
the mover's first move SHALL be one of the puzzle's key moves; any other first move SHALL end the episode immediately.
If the episode ends without the game ending, the result SHALL be `puzzle_miss`: the mover SHALL receive
`puzzle_miss_reward` (default 0) as terminal reward and the other side 0. A mate by the mover SHALL report the normal
win result. The board SHALL then reset to a new puzzle.

#### Scenario: mate found
- **WHEN** white plays Ra8# on a mate-in-one puzzle board
- **THEN** the board reports done with result `white_win` and white's terminal reward is the win reward

#### Scenario: mate missed
- **WHEN** white plays a non-mating move on a mate-in-one puzzle board
- **THEN** the board reports done with result `puzzle_miss`, white's terminal reward is `puzzle_miss_reward`, black's
  is 0, and the next position is a new puzzle

#### Scenario: opening board is unaffected
- **WHEN** a non-puzzle board plays a non-mating move
- **THEN** the game continues as before

#### Scenario: mate in two solved
- **WHEN** the mover plays the key move, the opponent replies, and the mover mates
- **THEN** the episode ends after three plies with the mover's win

#### Scenario: wrong first move
- **WHEN** the mover's first move on a mate-in-two board is not a key move
- **THEN** the episode ends after one ply with `puzzle_miss`

#### Scenario: right first move, mate missed
- **WHEN** the mover plays the key move, the opponent replies, and the mover does not mate
- **THEN** the episode ends after three plies with `puzzle_miss`

### Requirement: Training metrics split by source
Puzzle episodes SHALL be counted as puzzle attempts and puzzle solves, and SHALL
NOT be counted in the win, draw and loss rates of the windowed summary, which cover
opening games only.

#### Scenario: entropy split by board type
- **WHEN** a window has steps on puzzle boards and on opening boards
- **THEN** the summary reports normalised entropy separately for each, and the
  puzzle figure is absent when there are no puzzle boards

#### Scenario: window with puzzle and opening games
- **WHEN** a window contains 30 puzzle attempts of which 3 were mates, and 2
  opening games that were drawn
- **THEN** the summary reports puzzle_attempts 30, puzzle_solved_rate 0.1,
  total_games 2 and draw_rate 1.0

### Requirement: Puzzle fraction configuration
`puzzle_fraction` SHALL be a number in [0, 1], default 0.0 so existing configs are
unchanged, and out-of-range values SHALL be rejected with an error naming the
accepted range. The number of puzzle boards SHALL be `round(puzzle_fraction *
num_envs)` unless `puzzle_boards` is given, which SHALL take precedence and SHALL
be an integer in [0, num_envs]. When the count is above 0 at least one training
puzzle file SHALL be required. `puzzle_miss_reward` SHALL default to 0.

#### Scenario: out of range
- **WHEN** a config sets `puzzle_fraction: 1.5`
- **THEN** training refuses to start with an error naming the range [0, 1]

#### Scenario: fraction without a file
- **WHEN** a config sets `puzzle_fraction: 0.5` and no puzzle file
- **THEN** training refuses to start with an error naming the missing key

#### Scenario: explicit board count wins
- **WHEN** a config sets `puzzle_fraction: 0.5`, `puzzle_boards: 4` and 12 envs
- **THEN** 4 boards are puzzle boards

#### Scenario: board count out of range
- **WHEN** a config sets `puzzle_boards: 13` with 12 envs
- **THEN** training refuses to start with an error naming the range

### Requirement: Puzzle position files
A puzzle file SHALL be a CSV with one position per row: puzzle id, FEN of the
position where the side to move has a mate in one, the mating moves in UCI
separated by spaces, and the Lichess rating. The training and held-out files SHALL
share no puzzle id. Every stored FEN SHALL have at least one legal mating move.

#### Scenario: disjoint sets
- **WHEN** the training and held-out files are loaded
- **THEN** the intersection of their puzzle ids is empty

#### Scenario: every row is a mate in one
- **WHEN** any row's FEN is loaded and each listed move is played
- **THEN** the resulting position is checkmate

### Requirement: Weighted mix of puzzle sources
Puzzle boards SHALL be able to draw from several puzzle files with non-negative
weights that are normalised to one. Each draw SHALL pick a file with probability
equal to its weight and then a uniform position from that file. The mix SHALL be
deterministic for a given seed.

#### Scenario: equal weights
- **WHEN** two files have weights 0.5 and 0.5 and 1,000 draws are made
- **THEN** between 400 and 600 draws come from each file

#### Scenario: zero weight
- **WHEN** a file has weight 0
- **THEN** no draw comes from it

### Requirement: Self-play position harvest
A harvest SHALL play sampled games between the loaded checkpoint models, collect
every position in which the side to move has at least one mating move, remove
duplicate FENs, shuffle with a seed, and write a training file and a held-out
file in the puzzle file format with disjoint positions. Mating moves SHALL be
verified by the rules engine.

#### Scenario: every harvested row is a mate in one
- **WHEN** any harvested row's FEN is loaded and each listed move played
- **THEN** the resulting position is checkmate

#### Scenario: disjoint splits
- **WHEN** the harvested training and held-out files are loaded
- **THEN** no FEN appears in both

### Requirement: Mid-game start positions for game boards
When `midgame_boards` > 0 and `game_start_file` is set, the boards after the
puzzle boards, `[num_puzzle_envs, num_puzzle_envs + midgame_boards)`, SHALL start
every episode from a FEN sampled from the file and play a full game under the
normal rules and the ply cap. They SHALL NOT be flagged as puzzle boards.

#### Scenario: mid-game board plays a full game
- **WHEN** a mid-game board reaches a rules ending or the ply cap
- **THEN** the result is reported as a game result with `puzzle_boards` false and the board resets to a new sampled FEN

### Requirement: Puzzle records carry depth and key moves
A puzzle SHALL carry `mate_in` (1 or 2) and `key_moves` (UCI). Files with the
older `mating_moves` column SHALL load with `mate_in` 1.

#### Scenario: legacy file
- **WHEN** a CSV with columns `puzzle_id,fen,mating_moves,rating` is loaded
- **THEN** every puzzle has `mate_in` 1 and `key_moves` equal to the mating moves

### Requirement: Mate-in-two puzzles are verified at preparation
The preparation script SHALL keep a `mateIn2` puzzle only if its key move leaves
the opponent no reply that avoids mate on the next move (checked with a rules
engine).

#### Scenario: unforced line rejected
- **WHEN** some reply to the key move leaves no mating move
- **THEN** the puzzle is not written
