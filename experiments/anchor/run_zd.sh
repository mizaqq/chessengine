#!/bin/zsh
# Arm ZD (owner 2026-09-22: "go"): a binding anchor plus the step schedule that slowed drift.
#   prior_kl_beta 0.3  (ZIEGLER's 0.05 did not bend the drift curve; 0.3 makes a 0.3-nat/ply
#                       drift cost ~3.6 per game against a win of 2 -- the anchor must hold)
#   lr halves every 100 to 2.5e-5 (DECAY: alarm 600 vs 300)
# Question: does a leash that actually holds stop the collapse, and what does it cost in
# strength (Kickstarting's plateau)? Waits for BROAD so the GPU is not shared.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
until grep -q "BROAD all done" experiments/anchor/run_broad.log 2>/dev/null; do sleep 300; done
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20"
ARM=ZD; EXTRA="prior_kl_beta=0.3 lr_decay_interval=100 lr_decay_factor=0.5 min_lr=0.000025"
OUT=experiments/anchor/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
$PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-300 || true
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
$PY -m scripts.blunder_audit $OUT self=$OUT --games 20 --seed 1 --out experiments/blunder-audit/$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --games 20 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|1320"
echo "=== $ARM done $(date +%H:%M:%S)"
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR DECAY=experiments/width/DECAY ZIEGLER=experiments/anchor/ZIEGLER BROAD=experiments/anchor/BROAD ZD=$OUT --games 100 --seed 15 --workers 1 --out experiments/win-matrix/matrix_zd.json 2>&1 | grep -v OMP
echo "=== ZD all done $(date +%H:%M:%S)"
