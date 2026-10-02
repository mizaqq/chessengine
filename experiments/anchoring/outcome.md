# Anchoring test (2026-10-02)

Three arms from L95 (gae_lambda 0.95, ladder 1340), 600 updates each, recipe unchanged except `rehearsal_coef`.

| Arm | Rehearsal | Ladder (95%) | human_top1 @600 | KL to prior @600 | Entropy | Train time | Mean in matrix |
|---|---|---|---|---|---|---|---|
| L95 (start) | 0.5 | 1340 (1309-1371) | 0.476 | — | 0.34 | — | 0.458 |
| R05 | 0.5 | 1343 (1314-1373) | 0.464 | 0.28 | 0.33 | 4,559 s | 0.505 |
| R02 | 0.2 | 1342 (1310-1370) | 0.466 | 0.28 | 0.33 | 4,405 s | 0.500 |
| **R0** | 0 | **1371 (1340-1403)** | 0.418 | 0.71 | 0.20 | 3,380 s | **0.537** |

Matrix (400 games per pairing, seed 43, `matrix.json`; the score is the row against the column):

|  | L95 | R05 | R02 | R0 |
|---|---|---|---|---|
| L95 | - | 0.47 | 0.46 | 0.44 |
| R05 | 0.53 | - | 0.51 | 0.47 |
| R02 | 0.54 | 0.49 | - | 0.47 |
| R0 | 0.56 | 0.53 | 0.53 | - |

## Readings
- **Removing rehearsal is the first lever since the four-month data to move the ladder.**
  - R0 ladders 1371, the best of any checkpoint, +28 over R05.
  - It wins 0.53 against both rehearsed arms and 0.56 against its start, each over 400 games (SE ≈ 0.025).
  - The ladder and head-to-head agree, and R0 ranks first against every opponent.
- **Halving the weight does nothing.** R02 is indistinguishable from R05 in human_top1, KL and strength. Even 0.2 keeps the policy at the human level. Only removing rehearsal frees it.
- **The cost:**
  - human_top1 fell from 0.476 to 0.418, and KL to the prior rose from 0.28 to 0.71.
  - Game entropy fell from 0.34 to 0.20, the narrowing seen in NOBN_PLAIN on 2026-09-23.
  - This time the narrowing came with strength. With frozen BN there was no collapse: grad norm stayed flat, KL 0.011-0.014, and no alarm fired.
- **Gift audit:** R0 makes about as many gifts as the rehearsed arms (6.7 material gifts per 100 vs Stockfish 1320, 20 games). The strength comes from elsewhere.
- **Caveats:** this is one run. Entropy 0.20 is the level where earlier lines began to fall against their prior. Whether R0 keeps climbing or turns over is the next test.
