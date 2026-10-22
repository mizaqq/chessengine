# endgame-technique Specification

## Purpose
Teaches finishing technique with forced wins: generated bare-king positions with a
material list and a ply cap, plus a Lichess puzzle source restricted to endgames that
end in mate, so the conversion signal does not depend on a human defender's blunder.

## Requirements

### Requirement: Endgame-mate puzzle source
The puzzle preparation SHALL accept a theme filter and SHALL keep a puzzle only if it
carries every required theme and a `mateIn<N>` theme with N from 1 to 5. The stored
mate depth SHALL be N. Depth 1 SHALL be verified as a mate in one, depth 2 by the
forcing-move check, and depth 3 and above by replaying the solution to a checkmate,
as for the existing sets. The output SHALL be written under a name derived from the
filter and SHALL carry the solution line.

#### Scenario: endgame mate-in-two kept
- **WHEN** a puzzle has themes `endgame mateIn2 short` and its forcing move checks out
- **THEN** it is written with `mate_in` 2 and the two-move solution

#### Scenario: middlegame mate rejected by the filter
- **WHEN** the filter requires `endgame` and a puzzle has themes `middlegame mateIn1`
- **THEN** it is not written

### Requirement: Generated technique starts
A technique sampler SHALL produce start positions for a configured list of material
sets, each a string of the strong side's pieces beyond the king (for example `Q`,
`R`, `RR`, `QR`), with the strong side to move. Positions SHALL be legal, SHALL NOT
have the side to move in a position with a mate in one available, SHALL NOT be a
check on the strong king, and SHALL be drawn uniformly over the configured sets. The
strong side's colour SHALL be drawn at random. Each start SHALL carry the set's cap
in plies and the set label. Each start SHALL also carry a difficulty level: 0 = weak
king on a corner square with the strong king at distance 2 and every strong piece
within distance 4 of the weak king (within 2, nearly every queen position is a mate in
one or an illegal check and is rejected); 1 = weak king on an edge square with the strong
king within distance 3; 2 = weak king one square from an edge; 3 = unconstrained.
When the curriculum is on, a set's level SHALL be drawn uniformly from 0 to the set's
current level; when off, every start SHALL be level 3.

#### Scenario: queen start
- **WHEN** the sampler draws set `Q` with cap 40
- **THEN** the position has exactly a king and queen against a lone king, the queen's
  side is to move, no legal move mates at once, and the start carries cap 40 and label `Q`

#### Scenario: reproducible
- **WHEN** two samplers are built with the same seed and configuration
- **THEN** they produce the same sequence of starts

#### Scenario: level 0 start
- **WHEN** a level-0 `Q` start is generated
- **THEN** the weak king stands on a1, a8, h1 or h8, the strong king is exactly two
  squares away, and the queen is within four squares of the weak king

### Requirement: Technique board outcome
A technique board SHALL play from the start under its cap; reaching the cap without a
rules ending SHALL end the game as a draw. The board SHALL report success when the
strong side wins and failure otherwise, together with the set label. Successes and
failures SHALL be counted per label as `technique_attempts_<label>` and
`technique_success_rate_<label>` and SHALL NOT enter the self-play or finishing rates.

#### Scenario: mate inside the cap
- **WHEN** a `R` board with cap 60 ends in checkmate by the rook's side after 30 plies
- **THEN** a success for label `R` is reported and no finishing result is reported

#### Scenario: cap reached
- **WHEN** a `Q` board with cap 40 reaches 40 plies without a rules ending
- **THEN** the game ends as a draw and a failure for label `Q` is reported

### Requirement: Technique evaluation
When technique sets are configured, the periodic evaluation SHALL play a fixed
generated held-out set per label (same positions every evaluation, from a fixed seed),
both sides sampling from the learner, and SHALL report `technique_rate_<label>` and
`technique_games_<label>`.

#### Scenario: fixed positions
- **WHEN** the evaluation runs at update 50 and at update 100
- **THEN** the start positions for each label are identical

### Requirement: Good-starts curriculum
When the curriculum mode is `good_starts`, every generated start SHALL be assigned a
bucket from board geometry: the weak king's distance to the nearest edge (0, 1, 2 or 3),
the distance between the kings (2, 3, or 4 and more) and the nearest strong piece's
distance to the weak king (1-2, 3-4, or 5 and more). For each material set and bucket
the sampler SHALL keep the clean success rate over the last `technique_bucket_window`
clean episodes. A bucket with fewer results than the window SHALL count as unknown.
Starts SHALL be drawn from buckets in proportion to a weight: for unknown buckets a
prior by the weak king's edge distance (1, 0.5, 0.25, 0.1 for distance 0, 1, 2, 3) when
`technique_warm_start` is on, else 1; 1 for buckets whose rate lies within
[`technique_r_min`, `technique_r_max`];
`technique_replay_share` for buckets above `technique_r_max`; `technique_probe_share`
for buckets below `technique_r_min`. The drawn bucket's geometry SHALL be honoured by
the generator. Held-out evaluation SHALL keep unconstrained placement.

#### Scenario: band selects the learnable starts
- **WHEN** set `Q` has bucket A at rate 0.95, bucket B at rate 0.5, bucket C at rate 0.02
  and bucket D unknown, with replay share 0.2, probe share 0.1 and warm start off
- **THEN** the draw weights are A 0.2, B 1, C 0.1, D 1

#### Scenario: warm start begins near the goal
- **WHEN** no bucket is known yet and warm start is on
- **THEN** an unknown bucket with the weak king on an edge weighs 1 and one with the
  weak king three squares from every edge weighs 0.1

#### Scenario: geometry honoured
- **WHEN** the drawn bucket is (edge distance 0, king distance 2, piece distance 1-2)
- **THEN** the generated position has the weak king on an edge square, the strong king
  exactly two squares away and the nearest strong piece within two squares of the weak king

#### Scenario: teacher-made wins do not count
- **WHEN** a `Q` board is won after the demonstrator fired in that episode
- **THEN** no bucket's window is updated

### Requirement: Curriculum state persists with the checkpoint
Saving a checkpoint SHALL also write the curriculum state (per set and bucket, the
recent clean results) next to it, and `init_from` SHALL reload that state when present so
a continued run resumes where the curriculum stood. A checkpoint without the state file
SHALL start the curriculum fresh.

#### Scenario: resume
- **WHEN** a run ends with bucket B of `Q` at rate 0.5 over a full window and a new run
  starts from that checkpoint
- **THEN** the new run's first summary reports the same bucket rate before any new result

### Requirement: Curriculum dials
The summary SHALL report per set `technique_good_buckets_<set>` (buckets in the band),
`technique_graduated_<set>` (buckets above the band) and `technique_known_buckets_<set>`.

#### Scenario: counts
- **WHEN** set `Q` has 36 buckets of which 6 are known, 4 in the band and 2 above it
- **THEN** the summary shows known 6, good 4, graduated 2
