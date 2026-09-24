# Opponent-side arms from LONG_NOBN — 2026-09-23

## Step zero: gift audit against Stockfish 1320 (`scripts/blunder_audit_engine.py`, 20 games per colour, seed 1)

One-ply rules checks (no search on the network's side) on every ply of both players. A *gift* is a
move after which the other side has a mate in one (and another move would not have allowed one) or
can win >= 3 material net of the recapture (and could not before). *Punished* = the actual reply
cashes it in. `experiments/blunder-audit/engine_1320.json`.

| | LONG_NOBN | prior SLHI2_256 |
|---|---|---|
| result vs 1320 (40 games) | +13 -27 | +6 =1 -33 |
| network: material gifts / 100 plies | 7.3 | 9.3 |
| engine punishes them | 58% | 45% |
| network: mate gifts / 100 plies | 1.3 | 0.9 |
| engine punishes them | 100% | 94% |
| engine: material gifts / 100 plies | 4.1 | 3.8 |
| network punishes them | 81% | 74% |
| engine: mate gifts / 100 plies | 0.4 | 0.2 |
| network punishes them | 86% | 67% |
| losses containing a punished gift | 27 / 27 | 32 / 33 |
| median network ply of the first punished gift | 17 | 19 |

Reading:
1. **Every loss traces to a one-move gift.** All 27 losses of LONG_NOBN contain at least one gift
   that Stockfish cashed in, the first one typically around the network's 17th move. The network
   hangs material almost twice as often as the 1320 engine does (7.3 vs 4.1 per 100 plies).
2. **Taking is not the problem; giving is.** The network punishes the engine's gifts more reliably
   (81%) than the engine punishes the network's (58%). A 1320-rated Stockfish is deliberately
   sloppy: it lets 4 gifts in 10 go, about the same leniency as the learner's own self-play
   opponents (~60%). So the training opponents were not more lenient than the test opponent.
3. RL did move the dial: gifts 9.3 -> 7.3 per 100 plies from the prior to LONG_NOBN, and the
   network's own punishing 74% -> 81%. The ~200 Elo between them is mostly this.
4. Owner (2026-09-23): a reward-side gift penalty is off the table ("we tried this penalty on the
   rewards in the beginning and it didnt work"; the recorded early attempt is potential-based
   material shaping, `experiments/potential-based-shaping`, off since 2026-09-17). Levers left on
   the opponent side.

## Arms (600 guarded updates each from LONG_NOBN, recipe unchanged, only the pool opponents change)

| arm | change | question |
|---|---|---|
| REFEREE | `pool_referee true` | does an opponent that cashes in 100% of gifts cut the gift rate against Stockfish, and does the ladder follow? |
| PFSP_NOBN | `opponent_pool_sampling pfsp`, `opponent_pool_size 12` | now that runs are stable, does prioritising the opponents the learner loses to add anything? (the 2026-09-22 PFSP arm was confounded by the BN collapse) |

Claude's predictions (recorded before launch; owner skipped): REFEREE material gifts vs the engine
7.3 -> <= 5.5 per 100 plies, ladder +30 to +80 over 1170; PFSP_NOBN gifts unchanged within noise,
ladder within +-30 of LONG_NOBN, because all pool members share one lineage and prioritising among
them adds little diversity. Success criterion for the change: a 400-game ladder interval clear of
LONG_NOBN's (1130-1202).
Driver `run_referee_pfsp.sh`; results below when done.

## Results (2026-09-23, 11:19-17:48)

| | LONG_NOBN (start) | REFEREE (+600) | PFSP_NOBN (+600) |
|---|---|---|---|
| training time | - | 4.1 h | 1.9 h |
| human_top1 at 600 (prior 0.481) | 0.462 | 0.460 | 0.458 |
| prior_score at 600 (40-game alarm match) | 0.81 | 0.84 | 0.81 |
| pool score at 600 | - | 0.46 (refereed opponents) | 0.66 |
| own-game mate-in-1 / decisive | 0.43 / 0.75 | 0.51 / 0.88 | 0.53 / 0.85 |
| material gifts / 100 plies vs Stockfish 1320 | 7.3 | 6.8 | 6.3 |
| network punishes engine gifts | 81% | 77% | 80% |
| audit games vs 1320 (40) | +13 -27 | +15 =4 -21 | +7 =3 -30 |
| **400-game ladder** | 1170 (1130-1202) | 1197 (1157-1227) | **1217 (1182-1250)** |
| matrix vs LONG_NOBN (200) | - | 0.53 | 0.59 |
| matrix vs prior | 0.78 | 0.82 | 0.80 |

Details: the referee replaced 8.9% of the opponents' plies over the run; the learner scored only
0.46 against the refereed pool (0.375 vs the refereed prior) while scoring 0.84 against the bare
prior in the alarm match — the same network is a much harder opponent when it never misses a free
piece. PFSP's final weights: the prior at 0.02 (beaten every time, floor only), the games spread
almost evenly over the twelve snapshots (0.04-0.12 each); the learner scored 0.4-0.8 against
individual snapshots and 0.0 against the newest one (few games). Health identical in both arms:
grad norm 0.83-1.08, KL 0.008-0.013, entropy 0.38-0.41, no alarm. `matrix_opponent.json`.

Reading:
1. **Neither arm can be told apart from plain continuation.** LONG_NOBN's own 900 updates added
   ~40 ladder points; these 600 added +27 (REFEREE) and +47 (PFSP_NOBN), with every interval
   overlapping its neighbour's. The experiment lacks the control that would settle it — a +600
   continuation of LONG_NOBN with the pool unchanged — so the honest statement is: both opponent
   changes are compatible with zero effect, and the run-to-run band on this ladder is about ±35.
2. **The referee did not cut the gift rate** against Stockfish (7.3 -> 6.8, inside noise; the
   first punished gift came *earlier*, ply 14). Two possible reasons, both consistent with the data:
   only 5 of 16 boards carry the lesson and the learner scored 0.46 there, so most of its games
   still come from lenient opponents; and PPO at KL 0.01 per update moves the policy slowly on the
   rare plies (a gift is 7 plies in 100) — the signal is honest but small.
3. **PFSP behaved as designed and changed little**, as predicted: all members share one lineage,
   so sending games to the ones the learner loses to varies the opponent's strength, not its style.
   Its gift rate 6.3 and ladder 1217 are the best numbers so far, but see 1.
4. **Both arms lifted own-game finishing** (mate-in-1 0.43 -> 0.51/0.53, decisive 0.75 -> 0.85+).
   The referee's opponents convert, and the learner's games against them end; this may be the one
   real effect of the change, and it is a skill dial, not strength.
Prediction check: Claude's REFEREE prediction (gifts <= 5.5, +30..80) — wrong on gifts, the ladder
+27 is at the bottom of the range and inside noise. PFSP prediction (gifts unchanged, ladder within
±30) — gifts within noise (correct), ladder +47 (wrong, but see 1). Lesson: an arm that changes one
thing needs a same-length control from the same start when the baseline itself is still climbing.
Best checkpoint by the outside measure: `experiments/opponent/PFSP_NOBN` (1217, 2,100 updates in total).

**Control (night 2026-09-23/24):** CONTROL600 = LONG_NOBN + 600 with the pool unchanged (uniform, size 4,
no referee) laddered **1251 (1216-1280)**, above PFSP_NOBN 1217 and REFEREE 1197, and beat PFSP_NOBN 0.57
over 200 games. The opponent-side changes added nothing; the gains in both arms were the updates. PFSP
and the referee stay off. Details `experiments/width/outcome.md`.
