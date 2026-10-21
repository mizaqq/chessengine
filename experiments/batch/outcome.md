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

## B64L: B64 + 600 at 64 boards (2026-10-05, owner: "a")

- **Ladder:** 1391 (1361-1433), level with B64's 1401.
- **Matrix** (400 games per pairing, seed 59, `matrix_B64L.json`): B64L vs B64 0.52, B64L vs R0L 0.53, B64 vs R0L 0.57.
- **B64 vs R0L over 800 games** (this round and the B64 round): 0.545. So B64 > R0L holds, by about +30 Elo.
- **Training log:** grad norm stayed at 0.41-0.45, KL 0.012-0.013, entropy 0.15 → 0.13, prior_score 0.82-0.93. No turnover.
- **Training time:** 16,812 s against 10,070 s for B64. Cause not investigated.

**Reading:** the bigger batch lifted the plateau from ~1360 (16 boards) to ~1400 (64 boards). More updates at 64 boards
add nothing, just as more updates at 16 boards added nothing. That fits the batch, i.e. the gradient noise, setting the
level where training stalls. The direct test is to double the batch again (B128).

## B128: B64 + 600 at 128 boards (2026-10-12, owner: "we can continue")

~8k plies per update; every board role ×2 of B64's layout. Driver `run_b128.sh`.

| Arm | Updates from R0 | Ladder (95%) | vs SF 1320 / 1400 | Grad norm | Entropy | human_top1 | Time per update |
|---|---|---|---|---|---|---|---|
| B64 | 600 | 1401 (1371-1433) | 0.56 / 0.555 | 0.43 | 0.15 | 0.418 | 16.8 s |
| B64L | 1200 | 1391 (1361-1422) | — | 0.43 | 0.14 | 0.413 | 28.0 s |
| **B128** | 1200 | **1451 (1416-1483)** | 0.68 / 0.57 | 0.34 | 0.13 | 0.412 | 33.2 s |

Matrix (400 games per pairing, seed 83, `matrix_B128.json`): B128 vs B64 **0.58**, B128 vs B64L **0.51**, B64L vs B64 0.56.
Gift audit: 5.3 material gifts per 100 vs Stockfish 1320 (B64 5.7). KL 0.010, no KL stops, no alarm.

## Readings
- **A new best on the ladder: 1451**, +50 over B64. The CIs barely overlap. The gain shows at both levels, larger at 1320.
- **The rule is met against B64** (0.58 ≥ 0.54) but **not against the same-length control**: B128 vs B64L is 0.51. B64L
  also had 1,200 updates from R0, with half B128's plies per update.
- **B64L was not as flat as it looked.** It scored 0.56 vs B64 here and 0.52 in its own round: 0.54 over 800 games. Its ladder
  (1391) said flat; the matches say a small gain.
- **The ladder and the matches disagree** on B128 vs B64L: +60 on the ladder, even head to head. That is the same kind of
  disagreement seen before (workshop 4: non-transitivity). Either one could be the noisy one.
- **Gradient noise is no longer most of the gradient.** Doubling the batch took the grad norm from 0.43 to 0.34, a factor
  0.80. Pure noise would give 1/√2 = 0.71 (0.30). Some of what remains is signal, so further doubling should pay less.
- **Cost:** 33 s per update (2× B64), 5.5 h of training.
- **Provisional verdict:** B128 is at least as strong as anything so far and is the best checkpoint by the ladder. Whether the
  batch or just the extra 600 updates did it is not settled; a second ladder (another seed) for B128 and B64L, plus 400
  more games between them, would settle it.

## Confirmation (2026-10-13, owner: "yes")

Second ladder for each with seed 1 (`elo_seed1.json`) and 400 new games between them (seed 89, `matrix_B128_confirm.json`).

| | Ladder seed 0 | Ladder seed 1 | Mean of 800 ladder games | vs SF 1320 / 1400 (seed 1) |
|---|---|---|---|---|
| B64L | 1391 (1361-1422) | 1414 (1383-1447) | ~1402 | 0.57 / 0.58 |
| **B128** | 1451 (1416-1483) | 1481 (1447-1513) | **~1466** | 0.72 / 0.61 |

B128 vs B64L: 0.51 (seed 83) and 0.51 (seed 89), so **0.51 over 800 games** (SE 0.018, about +7 Elo).

## Readings
- **Both measures repeated themselves.** The ladder gap is about +64 at both seeds (+60 and +67), and the head-to-head is
  0.51 both times. Neither of them is a fluke; they genuinely disagree.
- **This is non-transitivity, not noise.** B128 is much better than B64L *against Stockfish* (0.72 vs 0.57 at 1320) and
  no better *against B64L*. The bigger batch improved what Stockfish punishes, not what this lineage exploits in itself.
  (The same pattern, the other way round, was LONG_WIDE384 vs CONTROL600 in workshop 6.)
- **Verdict:** the ladder is the outside measure, and our goal is strength against outside players, so **B128 is the
  new best checkpoint (~1466 over 800 ladder games)**. The batch lever is real, but self-play matches cannot see it.
- **Ladder seed noise:** both checkpoints rose by 23-30 points from seed 0 to seed 1, in line with the ±30 band.

## B128LR5: B128's recipe at lr 5e-5 (2026-10-22, owner: "yes")

This tests what the small PBT population drifted to (`experiments/pbt/outcome.md`): B64 + 600 at 128 boards with
learning_rate = min_lr = 5e-5 instead of 1e-4. Three ladder seeds each.

| Arm | Ladder seed 0 | seed 1 | seed 2 | Mean | KL per update | Entropy (end) | Grad norm |
|---|---|---|---|---|---|---|---|
| B128 (lr 1e-4) | 1451 | 1481 | 1495 | **~1476** | 0.0096 | 0.130 | 0.34 |
| B128LR5 (lr 5e-5) | 1395 | 1420 | 1426 | ~1414 | 0.0043 | 0.126 | 0.33 |

Head to head: B128LR5 vs B128 0.51 over 400 games (seed 113, `matrix_B128LR5.json`).

## Readings
- **A lower learning rate does not help at 128 boards.** The ladder is about 60 lower at every seed. The head to head is
  even, which is the familiar non-transitive pattern, so the ladder is the verdict.
- **It simply moved less.** KL per update was 0.0043, less than half of B128's, while the grad norm and entropy were
  about the same. 600 smaller steps travel less far.
- **This completes the pattern.** A bigger batch, the MMD magnet and a lower learning rate are three ways to reduce
  update noise. Each helps where the gradient is noisy (16 or 64 boards), and each drags once the gradient is smooth
  (128 boards, grad norm about 0.33). PBT found the lower lr at 16 boards, where it is the right answer, and that answer
  does not carry over to a different batch size.
- **B128's third ladder seed (1495)** puts its mean at ~1476. It is still the best checkpoint.
