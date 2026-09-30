# Attack probe (2026-09-29)

Question: before building an auxiliary attack/hanging-piece head (KataGo ownership target,
Wu 2019 §4), does the trunk already encode attacked and hanging pieces?

Method: `scripts/probe_attacks.py`, 23,609 positions from `midgame_starts_hi06.csv` (June 2026, a month
no prior trained on), 80/20 split. A linear probe (1x1, C -> 1) fits each rules-computed label per square
on the frozen trunk output. Metric: test AUC.

| Features | A_opp (opponent attacks square) | B (attacked, undefended) | C (loses an exchange) | C_not_B (defended, still loses) | C3 (loses >= 3) |
|---|---|---|---|---|---|
| input planes (floor) | 0.704 | 0.586 | 0.634 | 0.746 | 0.865 |
| random init 256x10 | 0.898 | 0.884 | 0.838 | 0.807 | 0.933 |
| slhi2_256 (SL prior) | 0.975 | 0.991 | 0.990 | 0.987 | 0.995 |
| CONTROL600 (prior + 2,100 PPO) | 0.977 | 0.990 | 0.991 | 0.988 | 0.997 |

Reading:
- The trunk sees current hanging pieces almost perfectly and linearly, including the case
  B misses (defended but attacked by a cheaper piece). An auxiliary head for these targets on the
  current position would teach nothing new.
- Supervised learning built this. PPO neither added to it nor eroded it (prior ~= CONTROL600).
- The gifts are therefore not a failure to see what is hanging now. They are either a failure to
  foresee what a move *leaves* hanging (a move-consequence problem) or a decision failure (sees it,
  plays it anyway).
- Limits: the positions are human midgames, not the network's own games. A linear readout proves the
  information is present, not that the policy head uses it.

Recommendation (pending the owner's decision): do not build the current-position attack head.

## Move-consequence probe (same day)

`scripts/probe_gift_moves.py`: CONTROL600 vs Stockfish 1320, 100 games per colour, sampled play as on the
ladder; every legal move at every network ply labelled with the gift audit's `classify` (allows mate in one,
or lets the opponent win >= 3 net material). 11,383 network plies, 801 gifts played (7.0 per 100, matching the
audit). Full numbers in `gift_moves.json`.

| | CONTROL600 | SL prior slhi2_256 (same positions) |
|---|---|---|
| positions where a gift and a safe move both exist | 67% | |
| uniform share of gift moves there | 21% | |
| policy mass on gift moves there | 8.1% | 10.2% |
| gifts per 100 if sampled (expected) | 7.0 | 8.4 |
| gifts per 100 if the argmax were played | 6.9 | 7.5 |

Of the 801 gifts played, 63% were the policy's top move, the median probability was 0.54, and only 17% were
low-probability draws (p < 0.1).

Reading:
- The policy pushes gift moves down by about 2.6x against uniform, but not to zero.
- Gifts are the network's preferred moves, not sampling slips. Greedy play would not reduce them (6.9 vs 7.0).
- PPO reduced them a little against the prior (7.5 -> 6.9 greedy).
- With probe 1, the picture is that the network sees what hangs now but does not foresee what its own move
  leaves hanging.
- Caveat: the rule counts ">= 3 net of one recapture". Stockfish 1320 cashed in only 56% of material gifts in
  the audit, so part of the set may be sound moves the rule mislabels.

## Value-drop probe: does training charge a gift? (same day)

The same script with V recorded at every learner ply. Advantages were recomputed under several lambdas over
the learner's own plies, with a terminal-only reward as in the recipe (`shaping: none`). 100 games per colour
against each opponent. The effect size is (gift mean − safe mean) / pooled std of the advantage.

| | vs SL prior (lenient, like the pool) | vs Stockfish 1320 (slightly stronger) |
|---|---|---|
| learner score | 0.84 | 0.34 |
| gifts per 100 / share punished by the reply | 5.2 / 81% | ~7 / 60% |
| lambda 1.0: gift vs safe mean advantage | +0.205 vs +0.199 | −0.260 vs −0.161 |
| lambda 1.0: effect size / gifts with positive advantage | **+0.01** / 67% | **−0.14** / 39% |
| lambda 0.9 effect size | −0.03 | −0.19 |
| lambda 0.0 effect size (value drop alone) | −0.15 | −0.13 |

Reading:
- Against a lenient opponent, the recipe's advantage does not tell gifts from safe moves at all. Two gifts in
  three get a *positive* advantage, because the learner wins anyway. The prior takes the piece 81% of the time
  but cannot convert it.
- Against a slightly stronger opponent, gifts get a clearly more negative advantage, even at lambda 1. This
  supports the owner's hypothesis: the training opponents are too weak to make a gift cost the game.
- Lowering lambda adds little. The value head barely drops after a gift (lambda-0 gap about 0.06), and it is
  calibrated to its opponents: against them a lost knight rarely decides the game.
- Consistent with the REFEREE null result: the referee took the piece, then played like the prior and could
  not convert.
