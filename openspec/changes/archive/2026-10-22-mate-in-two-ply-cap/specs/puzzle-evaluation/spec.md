## ADDED Requirements

### Requirement: Held-out mate-in-two metrics
For held-out puzzles with `mate_in` 2, the system SHALL score the most probable legal move of the side to move against
the puzzle's key moves (for `mate_in` 1 the mating moves come from the position, as in the mate-in-one requirement). It
SHALL report top-1 accuracy and the mean probability mass on the key moves.

#### Scenario: mate-in-two set
- **WHEN** a held-out file of mate-in-two puzzles is evaluated
- **THEN** a policy that always picks the key move scores top-1 1.0
