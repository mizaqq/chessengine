# Bigger batch (2026-10-05)

B64 = R0 + 600 updates with 64 boards (every role x4), ~4,096 plies per update, rehearsal 0, gae_lambda 0.95.
Compared with R0L = R0 + 1200 at 16 boards (half B64's plies, twice its updates).

| Arm | Plies seen | Ladder (95%) | human_top1 | Entropy | Grad norm | Train time |
|---|---|---|---|---|---|---|
| R0 | — | 1371 (1340-1403) | 0.418 | 0.20 | 0.84 | — |
| R0L | ~1.2M | 1359 (1328-1390) | 0.416 | 0.18 | 0.86 | 6,565 s |
| **B64** | ~2.5M | **1401 (1371-1433)** | 0.416 | 0.15 | **0.41** | 10,070 s |

Matrix (400 games per pairing, seed 53, `matrix_B64.json`): B64 vs R0 0.61, B64 vs R0L 0.52, R0L vs R0 0.55.
Against Stockfish 1320 and 1400, B64 scored 0.56 at both levels. Gift audit: 5.7 material gifts per 100 (R0L 6.6).

## Readings
- **The first checkpoint above 1400.** The ladder is +42 over R0L and +30 over R0, and the CIs barely overlap with R0L's.
  The ladder lifted at both levels.
- **Head to head the gain is smaller.** B64 scored 0.61 vs its start but only 0.52 vs R0L (about 1 SE). The ladder and the
  matrix disagree on size. The ladder is the outside measure, so it is the verdict, but a second ladder or more games
  would firm it up.
- **The bigger batch did what OpenAI Five describes.** Grad norm halved (0.84 to 0.41) because there is less noise per
  gradient, and KL per update was unchanged (0.010-0.013). Entropy kept narrowing (0.18 to 0.15) with no turnover;
  prior_score was 0.77-0.87.
- **Not yet separated:** a bigger batch vs simply more plies. B64 saw twice R0L's plies, and R0L showed that more plies at
  16 boards added nothing (0.52 vs R0 earlier, 0.55 here). That points to the batch, but it is not a clean test.
- Time: 16.8 s per update, 2.9x the 16-board run for 4x the plies.
