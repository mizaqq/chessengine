#!/bin/zsh
# Arm ZIEGLER (change prior-anchored-selfplay, owner 2026-09-22: "try ziegler"). Same recipe as
# KLPRIOR but the anchor is a per-ply reward penalty -0.05 * log(pi(a)/prior(a)) (Ziegler et al.
# 2019) instead of a KL term in the loss (KLPRIOR blew PPO's trust band from update 200).
# Waits for the anchor arms so the GPU is not shared. Then evals, ladder, 200-game matrix.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
until grep -q "ANCHOR ARMS all done" experiments/anchor/run_anchor_arms.log 2>/dev/null; do sleep 300; done
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20"
ARM=ZIEGLER; EXTRA="prior_kl_beta=0.05"
OUT=experiments/anchor/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
$PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-300 || true
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
$PY -m scripts.blunder_audit $OUT self=$OUT --games 20 --seed 1 --out experiments/blunder-audit/$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --games 20 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|1320"
echo "=== $ARM done $(date +%H:%M:%S)"
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR LONG256X=experiments/width/LONG256X DECAY=experiments/width/DECAY PFSP=experiments/anchor/PFSP ZIEGLER=$OUT --games 100 --seed 13 --workers 1 --out experiments/win-matrix/matrix_ziegler.json 2>&1 | grep -v OMP
echo "=== ZIEGLER all done $(date +%H:%M:%S)"
