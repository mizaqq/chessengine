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
  seeds, about 3.7 binomial SE apart (earlier: PLAIN4 vs PLAIN2 0.53 / 0.45 / 0.45). Likely causes are correlated games
  (shared openings and sampling paths). In practice the head-to-head band at 400 games is about ±0.05, and claims need
  800+ games pooled over several seeds.
- **Verdict:** MMD (α 0.05, magnet rate 0.02) is confirmed on the outside measure. It is adopted for the recipe on the
  ladder's evidence, with the caveat that it is not visible in self-play matches and not less exploitable. The next
  test is whether it stacks with the batch: MMD at 128 boards against B128 (~1466).
