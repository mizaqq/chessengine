# Baseline and sparring at scale (2026-10-01)

Three arms from PLAIN2 (ladder 1318, 1287-1347), 600 updates each, recipe unchanged. Driver `run.sh`.

| Arm | Change | Ladder (95%) | vs PLAIN2 | vs PLAIN4 | EV (mean of logs) | Gifts /100 vs SF 1320 | Gift effect vs SF (λ=1) |
|---|---|---|---|---|---|---|---|
| PLAIN2 | — | 1318 (1287-1347) | — | — | ~0.6 | — | — |
| PLAIN4 | plain +600 | 1331 (1301-1359) | 0.53 / 0.45 / 0.45 | — | 0.60 | 6.25 | −0.030 |
| SPAR4 | pool 3 + sparring 4 (SF 1320) | 1336 (1305-1364) | 0.55 | 0.53 | 0.63 | 7.53 | −0.013 |
| L95 | gae_lambda 0.95 | 1340 (1309-1371) | 0.53 | 0.55 | 0.71 | 6.29 | −0.275 |

## Readings
- **Plain training has flattened.** PLAIN4 played PLAIN2 three times, 200 games each (one per driver run): 0.53, 0.45 and 0.45. That averages 0.48 over 600 games. The ladder gain is +13, well inside the CI. The previous +600 gave +45.
- **Head-to-head noise is about ±0.07.** The same PLAIN2-vs-PLAIN4 pairing gave 0.53 and 0.45 (the game seeds differ by pairing order). The standard error of 200 games is about 0.035, so a single 200-game match cannot resolve differences below about 0.07. The "≥ 0.56" increase rule sits at the edge of that.
- **SPAR4: null.** Sparring score held at about 0.45 vs SF 1320 through the run. Gifts vs Stockfish were not lower (7.5 vs 6.2 per 100), and the probe's gift effect did not move.
- **L95: the best numbers, but within noise.** Explained variance rose from 0.60 to 0.71, which is expected because λ < 1 targets lean on V and are easier to fit. Against Stockfish, the network's own advantages now charge gifts (effect −0.27 vs −0.03), yet the gift rate is unchanged. Ladder 1340 and 0.55 vs PLAIN4 do not meet the increase rule.
- **All three ladders lie in 1331-1340 with overlapping CIs.** RL fine-tuning of this lineage has plateaued at about 1330.

## Follow-ups (2026-10-01, owner: "ok go with 1 then 2")

**1. L95 confirmation:** L95 vs PLAIN4 over 400 new games (seed 41) scored 0.54 (`matrix_confirm_L95.json`).

**2. SPL95** (SPAR4 layout + gae_lambda 0.95, PLAIN2 + 600): ladder 1342 (1311-1369). The 4-way matrix (`matrix_SPL95.json`, 200 games per pairing):

|        | PLAIN2 | SPL95 | PLAIN4 | L95 |
|---|---|---|---|---|
| PLAIN2 | - | 0.40 | 0.55 | 0.41 |
| SPL95 | 0.60 | - | 0.54 | 0.42 |
| PLAIN4 | 0.45 | 0.46 | - | 0.50 |
| L95 | 0.58 | 0.58 | 0.50 | - |

- **SPL95 vs L95: 0.42. Sparring is null at best, and possibly harmful.** Gifts vs Stockfish were 6.45 per 100 against L95's 6.29. The sparring score was noisy (0.41-0.63) with no trend.
- **L95, all games pooled:**
  - vs PLAIN4: 0.55 / 0.54 / 0.50 over 800 games, mean 0.53 (about +20 Elo, under 2 SE).
  - vs PLAIN2: 0.53 / 0.59 over 400 games, mean 0.56.
  - Small and probably real, but the ladder cannot resolve it.
- **The ladder and head-to-head disagree.** PLAIN4 is below PLAIN2 head to head (0.47 over 800 games) but above it on the ladder (1331 vs 1318). Both differences are within noise.
- **Training time:** SPL95 took 12,173 s, against 6,116 s for SPAR4 with the same layout. The cause was not investigated; it was possibly machine load.
- **Verdict:** gae_lambda 0.95 is a small positive and a candidate recipe default. Sparring stays off. The lineage plateau (~1340) stands.
