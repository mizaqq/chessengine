#!/bin/zsh
# Arm BROAD (owner 2026-09-22: "have more midgames ... random opening"; "We can continue with next
# experiments"). Same recipe as LONG256X / the anchor arms, but every game board starts from a
# human middlegame of the high-Elo set: midgame_boards 9 (all non-puzzle, non-finishing boards;
# the 5 pool boards are among them) and game_start_file = midgame_starts_hi.csv (50k positions from
# 2026-07 games, both players >= 2000; the arms so far used the 2013 low-Elo default). Question: does
# keeping the visited positions human-like delay or prevent the forgetting collapse and help the
# transfer to Stockfish? Waits for ZIEGLER so the GPU is not shared.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
until grep -q "ZIEGLER all done" experiments/anchor/run_ziegler.log 2>/dev/null; do sleep 300; done
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20"
ARM=BROAD; EXTRA="midgame_boards=9 game_start_file=data/games/midgame_starts_hi.csv"
OUT=experiments/anchor/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
$PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-300 || true
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
$PY -m scripts.blunder_audit $OUT self=$OUT --games 20 --seed 1 --out experiments/blunder-audit/$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --games 20 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|1320"
echo "=== $ARM done $(date +%H:%M:%S)"
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR DECAY=experiments/width/DECAY ZIEGLER=experiments/anchor/ZIEGLER BROAD=$OUT --games 100 --seed 14 --workers 1 --out experiments/win-matrix/matrix_broad.json 2>&1 | grep -v OMP
echo "=== BROAD all done $(date +%H:%M:%S)"
