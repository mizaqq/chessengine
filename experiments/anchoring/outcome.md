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

## Long runs (2026-10-02, owner: "Okay agreed on recomendations")

R0L = R0 + 1200 (rehearsal 0), R05L = R05 + 1200 (rehearsal 0.5). Matrix of 400 games per pairing (seed 47, `matrix_long.json`; the score is the row against the column):

|  | R0 | R05 | R0L | R05L |
|---|---|---|---|---|
| R0 | - | 0.57 | 0.48 | 0.52 |
| R05 | 0.43 | - | 0.49 | 0.45 |
| R0L | 0.52 | 0.51 | - | 0.52 |
| R05L | 0.48 | 0.55 | 0.48 | - |

| Arm | Ladder (95%) | human_top1 | KL to prior | Entropy | Train time |
|---|---|---|---|---|---|
| R0 | 1371 (1340-1403) | 0.418 | 0.71 | 0.20 | 3,380 s / 600 |
| R0L | 1359 (1328-1390) | 0.416 | 0.76 | 0.18 | 6,565 s / 1200 |
| R05L | 1362 (1332-1391) | 0.456 | 0.38 | 0.29 | 26,880 s / 1200 (4x slower than usual; cause not investigated) |

## Readings
- **R0 beats R05 again:** 0.57 here, 0.55 over 800 games in total. Removing rehearsal gives a real jump.
- **R0L did not climb further.**
  - It scored 0.52 vs R0 (+1200 updates for about +14 Elo, within noise), and its ladder is 1359.
  - There is no turnover either: prior_score 0.78-0.88, grad norm flat, entropy 0.17-0.20 and stable.
  - Without the anchor, the network stops improving at a new, slightly higher level.
- **The anchored control catches up.**
  - R05L scored 0.55 vs R05, so rehearsal 0.5 still learns, slowly. It scored 0.48 vs R0 and 0.48 vs R0L.
  - R05 + 1200 is close to R0 + 0.
  - So rehearsal mostly **slowed** the climb rather than capping it. Both lines end in about the same band (ladder 1359-1371, all CIs overlap).
- **Verdict:** this network and the model-free self-play recipe top out around 1360. Removing rehearsal reaches that level about 1,200 updates sooner, at the cost of human_top1 (0.42 vs 0.46).
- **Recipe:** rehearsal 0 once the run starts from a strong RL checkpoint. Best checkpoint: R0 (1371), with R0L and R05L tied within noise.
