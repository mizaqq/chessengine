## MODIFIED Requirements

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

## ADDED Requirements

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
