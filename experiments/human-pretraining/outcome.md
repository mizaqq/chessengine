
## 2026-09-21: priors on more and better data, wider networks (GPU)

Owner: "we should fix data there"; "newer data"; "the next one we will test should be 256".

| prior | data | positions | held-out top-1 (own set) | m1 / m2 puzzles | own-game m1 | vs slbig192, decisive |
|---|---|---|---|---|---|---|
| sl (128) | 2013-12, Elo >= 1500 | 299k | 0.341 | 0.169 / 0.132 | 0.036 | (loses 24-1 to slbig128) |
| sl192 | same | 299k | 0.338 | 0.161 / 0.144 | 0.070 | - |
| slbig128 | 2013-12 | 1.43M | 0.405 | 0.261 / 0.224 | 0.096 | 15-10 |
| slbig192 | 2013-12 | 1.43M | 0.404 | 0.267 / 0.253 | 0.071 | - |
| sl2m192 | 2013-12 + 2014-01 | 2.85M | 0.432 | 0.369 / 0.333 | 0.184 | **23-7** |
| slhi256 | 2026-08, Elo >= 2000 (streamed) | 2.85M | 0.447 (Elo>=2000 set) | **0.469 / 0.378** | **0.226** | **19-3**; vs sl2m192 16-11 |

Reading.
- **Quantity:** 299k -> 1.43M -> 2.85M at Elo 1500 gives 0.341 -> 0.405 -> 0.432 held-out and
  23-7 in games for the last doubling. The log-linear curve has not bent (Tuyls et al. 2023).
- **Quality:** the same 2.85M positions from players rated >= 2000 (streamed from the 30 GB
  August 2026 dump, headers checked before parsing) with a 256-filter network beat the
  two-month 1500 prior 16-11 and lifted mate-in-1 puzzles 0.369 -> 0.469 with zero RL.
  Its held-out top-1 is on a different set and is not comparable; the matrix is.
- **Width:** null at 299k (sl vs sl192) and at 1.43M (slbig128 vs slbig192, 15-10). The 256 run
  confounds width with data quality; the RL stage (LONG256 vs LONG192B) is where width showed
  before (LONG192 beat LONG128 28-16).
- GPU wall clock: 13 / 32 / 43 min for 1.43M x 2 ep (192), 2.85M x 2 ep (192), 2.85M x 2 ep (256).

Next: LONG256 = slhi256 + 600 updates on today's recipe (LONG192B as the comparison point).

## 2026-09-22 night: two high-Elo months (slhi2_256)

| prior | positions (Elo >= 2000) | held-out top-1 (own set) | eval CE | m1 / m2 puzzles | own-game m1 | vs slhi256, 200 games |
|---|---|---|---|---|---|---|
| slhi256 | 2.85M (2026-08) | 0.447 | 1.784 | 0.469 / 0.378 | 0.226 | - |
| slhi2_256 | 5.70M (2026-07 + 08) | **0.471** | **1.685** | **0.635 / 0.464** | 0.283 | **104-28** |

Doubling the high-Elo data: mate-in-1 puzzles 0.47 -> 0.63 with zero RL (LONG3, the old
lineage's best after ~2,000 RL updates, had 0.81), and 104-28 in games against the one-month
prior. The bare slhi2_256 also beats LONG256G (600 guarded RL updates on the one-month prior)
79-55. The prior curve has not bent; the streamed build took 30 min, the 256 pretraining 77 min
on the GPU. Next month (2026-06) is the same cost again.

## 2026-09-23 night: width at fixed data (slhi2_384)

| prior | params | pretraining | held-out top-1 / CE | m1 puzzles | own-game m1 | 400-game ladder | vs slhi2_256 (200) |
|---|---|---|---|---|---|---|---|
| slhi2_256 | 21.5M | 77 min | 0.471 / 1.685 | 0.635 | 0.283 | 965 (906-1015) | - |
| slhi2_384 | 36.2M | 168 min | 0.476 / 1.665 | 0.668 | 0.419 | 989 (935-1036) | 0.51 |

Third null result for width at fixed data (after 128 vs 192 at 299k and 1.43M). The prior stage is
data-limited. Next: four months (`run_four_months.sh`, 2026-06 + 2026-05 added, ~11.4M positions).

## 2026-09-24: four high-Elo months (slhi4_256) and DATA4_256

`run_four_months.sh`. 2026-06 and 2026-05 streamed (30 min each, 375k games kept per month), merged
with the two-month set: 11.40M train / 602k eval positions. 256x10, 2 epochs, 165 min.

| | slhi2_256 (5.7M) | slhi4_256 (11.4M) | REHEARSE_NOBN_F (slhi2 + 600) | WIDE384 (384 prior + 600) | DATA4_256 (slhi4 + 600) |
|---|---|---|---|---|---|
| held-out top-1 / CE (own set) | 0.471 / 1.685 | 0.493 / 1.595 | - | - | - |
| mate-in-1 puzzles | 0.635 | 0.719 | - | - | - |
| human_top1 (shared 6k dial) | 0.481 | - | 0.476 | 0.474 | **0.487** |
| gifts / 100 plies vs 1320 | 9.3 | - | - | 7.4 | 7.5 |
| **400-game ladder** | 965 (906-1015) | **1140 (1097-1177)** | 1128 (1089-1166) | 1149 (1109-1183) | **1206 (1169-1234)** |
| vs slhi2_256 (200) | - | 0.71 | - | 0.81 | 0.84 |

Matrix (seed 24): DATA4_256 0.59 vs PFSP_NOBN (1217, 2,100 updates), 0.61 vs WIDE384, 0.64 vs its prior.

Reading:
1. **Doubling the data again moved the prior by ~175 ladder points** (965 -> 1140), the same as 600 RL
   updates on the old prior had. The bare four-month prior is level with REHEARSE_NOBN_F and ahead of
   the 384 prior (989). Third doubling, third gain; the curve has still not bent. Width gave +24.
2. **RL on top of it stacks**: DATA4_256 at 600 updates ladders 1206 (+66 over the bare prior, +78 over
   the same-budget slhi2 arm) and beats PFSP_NOBN, which has 2,100 updates, 0.59 head to head. Human
   agreement on the shared dial is 0.487 — above every earlier RL checkpoint and above the old prior.
3. The RL gain per 600 updates is smaller from this prior (+66) than from the two-month one (+163 to
   REHEARSE_NOBN_F), while the gift rate vs Stockfish is unchanged (7.5): the ladder moved by better
   moves elsewhere, the one-ply gifts remain. Prior_score fell to 0.61 at 600 (from 0.72 at 500):
   40-game noise or a stronger prior being harder to beat — a continuation will say.
Prediction check: Claude predicted prior 1000-1050 (actual 1140: under-predicted the data gain again)
and the arm +50..100 over 1128 (actual +78: correct).
Next: continue DATA4_256 (the 256 line gained ~+80 per 600 to 2,100 updates); a fifth and sixth month
cost 30 min each to stream and ~1.4 h more pretraining.
