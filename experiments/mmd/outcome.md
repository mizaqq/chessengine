# Moving-magnet regulariser (2026-10-14, change mmd-magnet)

MMD64 = B64 + 600 updates at 64 boards. It adds `mmd_alpha` 0.05 × KL(π ‖ magnet), where the magnet is a copy of the
learner whose weights move 2% toward the learner's after each update (Sokota et al. 2023, eq. 10 and App. H.5). The PPO
clip, the KL guard and the entropy bonus are unchanged. Control: B64L (the same without the magnet).

| Arm | Ladder seed 0 | Ladder seed 1 | Mean | vs SF 1320 / 1400 (seed 1) | Gifts /100 (seed 2, 80 games) | Entropy (end) | human_top1 |
|---|---|---|---|---|---|---|---|
| B64L | 1391 (1361-1422) | 1414 (1383-1447) | ~1402 | 0.57 / 0.58 | 5.19 | 0.137 | 0.413 |
| **MMD64** | 1439 (1406-1471) | 1455 (1422-1486) | **~1447** | 0.65 / 0.61 | 5.15 | 0.131 | 0.42 |

Matrix (400 games per pairing, seed 101, `matrix_MMD64.json`): MMD64 vs B64L **0.55**, MMD64 vs B64 **0.56**, B64L vs
B64 0.53.

Magnet and health over the run:
- `magnet_kl` was steady at 0.04-0.06 throughout, with no growth;
- entropy was 0.146 at 50 updates, 0.148 at 200 and 0.131 at 600;
- KL 0.012-0.014, KL stops in 0-20% of updates, grad norm about 0.42, human_top1 about 0.415;
- 24.6 s per update, against B64L's 16.8 s nominally (B64L's own run also slowed to 28 s at times).

## Exploitability test

A fresh copy of each target trained 200 updates on 64 boards, all against the frozen target, with a fresh optimizer.

| Target | Exploiter score at updates 1-50 | at 151-200 | Score by update 40 |
|---|---|---|---|
| MMD64 | 0.62 | **0.81** | 0.69 |
| B64L | 0.56 | **0.79** | 0.56 |

## Readings
- **First technique since the batch to meet its rule.** The ladder mean is ~1447 against B64L's ~1402 (+45, more than
  the 30 required), and the matches agree: 0.55 vs B64L and 0.56 vs B64 over 400 games each, about 2 SE. Unlike B128,
  the ladder and the matches point the same way.
- **But not for the reason the theory gives.** MMD64 is *not* less exploitable. An exploiter reaches 0.81 against it
  and 0.79 against B64L, and it got ahead of MMD64 faster in the first 50 updates. The magnet did not make the policy
  harder to exploit.
- **Both targets are very exploitable.** A copy trained only 200 updates against a frozen network beats it about 80% of
  the time. Whatever these policies are, they are far from an equilibrium. That is the self-play non-transitivity seen
  with B128, measured directly.
- **What the magnet changed:**
  - Entropy stayed about 0.145 for the first 350 updates, where B64L had already narrowed. It ended slightly below
    B64L's.
  - `magnet_kl` stayed flat, so the learner kept a near-constant distance from where it was ~50 updates earlier.
  - The term is tiny in loss terms (α·KL ≈ 0.0025). A plausible reading is a gentle smoothing of the update direction,
    an average over recent policies, rather than equilibrium-seeking.
- **Caveat:** this is one run with one seed. 0.55 over 400 games is about 2 SE, and the ladder gap is about 1.5 CI
  half-widths. It is consistent across both measures, but a second seed would make it solid.
- **Verdict:** adopted provisionally; confirm with a second seed. Gifts are unchanged (5.15 vs 5.19). Best by ladder is
  still B128 (~1466), but MMD64 reached ~1447 at half B128's batch.

## Confirmation: second training seed (2026-10-14, owner: "1")

MMD64S2 is MMD64's recipe with training seed 43 instead of 42. Driver arm `MMD64S2`.

| Arm | Ladder seed 0 | Ladder seed 1 | Mean |
|---|---|---|---|
| B64L | 1391 | 1414 | ~1402 |
| MMD64 | 1439 | 1455 | ~1447 |
| **MMD64S2** | 1423 (1391-1456) | 1470 (1435-1507) | **~1447** |

Matrix (400 games per pairing, seed 103, `matrix_MMD64S2.json`): MMD64S2 vs B64L 0.52, MMD64S2 vs MMD64 0.51, **MMD64 vs
B64L 0.45**. In seed 101 the last pairing was 0.55. The raw counts differ (MMD64 won 195 then 156 games), so this is not
a bookkeeping error.

Training dials matched MMD64: `magnet_kl` 0.04-0.06 and flat, entropy 0.146 → 0.136, KL about 0.012, human_top1 about
0.425.

## Readings
- **The ladder gain repeats exactly.** Both MMD seeds average ~1447, and all four MMD ladders (1423-1470) lie above both
  of B64L's (1391, 1414). With a ladder SD of about 20 per measurement, +45 is about 2.5 SE.
- **The head-to-head gain does not.** MMD vs B64L across the three matches is 0.55, 0.45 and 0.52, which pools to about
  0.505 over 1,200 games: even. This is the B128 pattern again. The gain shows against Stockfish and not against the
  lineage's own sibling.
- **A 400-game match is noisier than its standard error says.** The same pairing went 0.55 and then 0.45 under two
  seeds, 2.6 SE of a difference of two independent matches apart (earlier: PLAIN4 vs PLAIN2 0.53 / 0.45 / 0.45). Likely causes are correlated games
  (shared openings and sampling paths). In practice the head-to-head band at 400 games is about ±0.05, and claims need
  800+ games pooled over several seeds.
- **Verdict:** MMD (α 0.05, magnet rate 0.02) is confirmed on the outside measure. It is adopted for the recipe on the
  ladder's evidence, with the caveat that it is not visible in self-play matches and not less exploitable. The next
  test is whether it stacks with the batch: MMD at 128 boards against B128 (~1466).

## Does MMD stack with the batch? MMD128 (2026-10-16, owner: "1")

MMD128 = B64 + 600 updates at 128 boards (B128's layout) with the magnet (α 0.05, rate 0.02). Control: B128.

| Arm | Ladder seed 0 | Ladder seed 1 | Mean | Grad norm | KL per update | Entropy (end) |
|---|---|---|---|---|---|---|
| B128 | 1451 | 1481 | ~1466 | 0.34 | 0.0096 | 0.13 |
| MMD64 | 1439 | 1455 | ~1447 | 0.42 | 0.013 | 0.131 |
| **MMD128** | 1444 (1410-1476) | 1399 (1368-1432) | **~1422** | 0.33 | 0.0089 | 0.128 |

Matrix (400 games per pairing, seed 107, `matrix_MMD128.json`): MMD128 vs B128 **0.46**, MMD128 vs MMD64 0.53, B128 vs
MMD64 0.52.

## Readings
- **It does not stack; it subtracts.** MMD128 ladders about 44 below B128 and scores 0.46 against it. It is not above
  MMD64 either (0.53 head to head, a ladder about 25 lower).
- **This fits "the magnet and the batch do the same job".**
  - At 128 boards the gradient is already smooth (grad norm 0.33).
  - The magnet then only slows the step: KL per update was 0.0089, the lowest of any run, with no KL stops.
  - At 64 boards the same pull helped (+45 over B64L), and that is where the gradient is noisier.
  - Both are ways to average out update noise. Once one has done it, the other adds only drag.
- **Ladder noise is larger than one CI suggests.** MMD128's two ladders differ by 45 points, and MMD64S2's by 47. Across
  the recent checkpoints, two seeds differ by 16-47 points, so a single ladder reading is good to about ±30.
- **Cost:** 98.9 s per update, about 3× B128's. Some of that is the magnet's extra forward pass at 8k plies per update,
  and probably machine load; it was not investigated. Training took 16.5 h.
- **Verdict for the change:** MMD helps at 64 boards (confirmed on two seeds, ladder only) and not at 128. It stays
  available (`mmd_alpha`), but **it is not part of the default recipe**. The default remains the bigger batch, and B128
  (~1466) stays the best checkpoint.
