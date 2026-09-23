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
