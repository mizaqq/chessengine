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
