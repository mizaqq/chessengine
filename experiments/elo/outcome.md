# Elo ladder vs Stockfish (change elo-eval) — outcome, 2026-09-22

Method: `scripts/eval_elo.py`, Stockfish `UCI_LimitStrength` at UCI_Elo 1320/1400/1500/1700/1900,
20 games per colour per level (200 per checkpoint), 20 ms per engine move, network sampled.
Logistic MLE with draws as half a win, 200-sample bootstrap. Scale is CCRL blitz per Stockfish
`src/search.h`; 1320 is the floor, so every number below is an extrapolation and only the
ordering and the raw scores at 1320 should be trusted.

| Checkpoint | Lineage | vs 1320 | vs 1400 | Fit (95%) |
|---|---|---|---|---|
| SLHI2_256 | supervised only, 256x10, 5.7M positions both players >= 2000 | +4 =1 -35 | +3 =1 -36 | 932 (773-1024) |
| LONG256X | SLHI2_256 + guarded PPO (weights of update 200) | +1 =1 -38 | see elo.json | 868 (694-977) |
| SL | old 128x10 prior, 299k positions | +0 =0 -40 | +0 =0 -40 | 428 (400-628) |
| LONG3 | old 128 lineage, most RL | +0 =0 -40 | +0 =0 -40 | every game lost |

Raw files: `experiments/width/LONG256X/elo.json`, `experiments/human-pretraining/slhi2_256/elo.json`,
`experiments/human-pretraining/sl/elo.json`, `experiments/endgame-technique/LONG3/elo.json`.

## 400-game ladders (2026-09-22/23, `long_*.json` and `<run>/elo.json`)

| Checkpoint | Recipe | Fit (95%) |
|---|---|---|
| SLHI2_256 (prior) | supervised only | 965 (906-1015) |
| ZIEGLER | reward-KL 0.05 + lr decay | 957 |
| DECAY | guarded PPO, lr decay | 998 (942-1045) |
| REHEARSE_D | rehearsal 0.5, lr decay, BN refresh on (weights of 100) | 1047 (996-1094) |
| REHEARSE_NOBN | frozen BN, rehearsal 0.5, lr decay, 600 | 1116 (1072-1155) |
| REHEARSE_NOBN_F | frozen BN, rehearsal 0.5, flat lr 1e-4, 600 | 1128 (1089-1166) |
| NOBN_PLAIN | frozen BN, no rehearsal, lr decay, 600 | 1130 (1088-1164) |
| LONG_NOBN | REHEARSE_NOBN_F + 900 (1,500 total) | 1170 (1130-1202) |
| REFEREE | LONG_NOBN + 600, pool opponents always punish | 1197 (1157-1227) |
| PFSP_NOBN | LONG_NOBN + 600, PFSP over 12 snapshots | 1217 (1182-1250) |
| SLHI2_384 (prior) | supervised only, 384x10 | 989 (935-1036) |
| WIDE384 | SLHI2_384 + 600 recipe updates | 1149 (1109-1183) |
| **CONTROL600** | LONG_NOBN + 600, pool unchanged | **1251 (1216-1280)** |
| SLHI4_256 (prior) | supervised only, four high-Elo months, 11.4M positions | 1140 (1097-1177) |
| DATA4_256 | SLHI4_256 + 600 recipe updates | 1206 (1169-1234) |
| SLHI2_256x20 (prior) | supervised only, 256x20, two months | 1000 (951-1049) |
| DEEP20 | SLHI2_256x20 + 600 recipe updates | 1162 (1124-1194) |
| LONG_WIDE384 | WIDE384 + 1,500 (2,100 total) | 1220 (1184-1253) |

Every frozen-BN arm clears the prior's interval; each further 600-900 updates adds ~30-50 with
intervals overlapping (run-to-run band about ±35; opponent-side arms lacked a plain-continuation control). Details in `experiments/anchor/outcome.md` and `experiments/rehearsal/outcome.md`.

## Reading

1. The whole jump from the old line to the new one came from supervised learning (data quality,
   data quantity, width). RL added nothing measurable against an outside opponent in either lineage.
2. LONG256X beats its prior 92-62 head to head yet scores no better (slightly worse, intervals
   overlap) on the ladder. Self-play gains were partly opponent-specific: the non-transitive part of
   the game (Balduzzi 2019). The internal 200-game matrix is therefore not sufficient evidence of
   strength; new arms are put on the ladder as well.
3. Owner (2026-09-22): "this is enough, i just wanted to see the estimate, 1 win is good enough for
   me" — no handicap levels or Maia opponents; the ladder stays as the transfer check.

Prediction check: none recorded by the owner. Claude's expectation before the run was "well below
1320 for every checkpoint, LONG256X ahead of SLHI2_256"; the second half was wrong.
