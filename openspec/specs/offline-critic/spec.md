# offline-critic Specification

## Purpose
Learn how good each human move was from whole human games, offline (Implicit Q-Learning). The resulting critic
supplies the advantage for policy extraction and diagnostics.

## Requirements

### Requirement: Whole-game transition data
In whole-game mode, game preparation SHALL keep every ply of every kept game, in order. Each row SHALL also store:
- the game id;
- the ply number;
- whether it is the game's last ply.

A row's next state SHALL be the following row only when that row has the same game id and ply + 1. Otherwise the row
has no successor. Held-out rows SHALL also store the position's FEN and the move played. Train and held-out SHALL be
split by game.

#### Scenario: Consecutive rows form a transition
- **WHEN** rows 10 and 11 have game 7, plies 4 and 5, and row 11 is not last
- **THEN** row 10's next state is row 11, and row 10 is not terminal

#### Scenario: Last ply
- **WHEN** row 42 is game 7's last ply
- **THEN** row 42 is terminal and has no next state

#### Scenario: Gap from a skipped move
- **WHEN** rows 20 and 21 have game 9, plies 3 and 5, because ply 4 could not be encoded
- **THEN** row 20 has no successor and is excluded from the TD loss

### Requirement: Two-player TD target for Q
The critic SHALL regress Q(s, a) for the move played onto:
- r + gamma·(−V(s')) when the row has a successor, where s' is seen from the opponent's side and the minus sign
  converts the opponent's value to the mover's;
- r when the row is terminal.

r SHALL be the game result from the mover's side on the last ply (+1, −1, −0.25 for a draw) and 0 otherwise. V(s')
SHALL carry no gradient.

#### Scenario: Mid-game move
- **WHEN** r = 0, gamma = 0.99 and V(s') = 0.5
- **THEN** the Q target is −0.495

#### Scenario: Winning last move
- **WHEN** the row is the last ply, and the mover won
- **THEN** the Q target is 1.0

#### Scenario: Drawn last move
- **WHEN** the row is the last ply of a draw
- **THEN** the Q target is −0.25

### Requirement: Expectile value loss
The critic SHALL fit V(s) by minimising |tau − 1(u < 0)|·u², with u = Q_target(s, a) − V(s), where Q_target comes
from the target critic with no gradient.

#### Scenario: Asymmetric weighting
- **WHEN** tau = 0.7
- **THEN** u = +0.5 costs 0.175 and u = −0.5 costs 0.075

#### Scenario: The fixed point leans toward better moves
- **WHEN** a position has two equally frequent moves with Q_target +1 and −1, and tau = 0.7
- **THEN** the loss is minimised at V = 0.4

#### Scenario: tau 0.5 is the mean
- **WHEN** the same two moves are used with tau = 0.5
- **THEN** the loss is minimised at V = 0

### Requirement: Target critic by Polyak averaging
After every critic step, each target parameter SHALL become (1 − alpha)·target + alpha·online, with alpha 0.005 by
default.

#### Scenario: One update
- **WHEN** the target parameter is 1.0 and the online parameter is 0.0
- **THEN** after one update the target parameter is 0.995

### Requirement: Critic diagnostics
On held-out games, the diagnostic SHALL report:
- V's explained variance against the game result;
- the mean and count of Q_target − V for human moves flagged as gifts by the gift classifier (material or mate),
  and the same for the other moves;
- the difference between the two means.

#### Scenario: Reported fields
- **WHEN** the diagnostic runs on a critic and the held-out set
- **THEN** the output contains `v_explained_variance`, `gift_adv_mean`, `gift_count`, `safe_adv_mean`, `safe_count`
  and `gift_minus_safe`
