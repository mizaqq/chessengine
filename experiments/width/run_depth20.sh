#!/bin/zsh
# Depth test, 2026-09-24 (owner: "we should run a depth training now to see if it helps"). Width at fixed
# data was null (slhi2_384 = slhi2_256 0.51 h2h; WIDE384 1149 vs REHEARSE_NOBN_F 1128). Same design with
# depth: 256x20 (33.3M params; AlphaZero's chess shape was 256 x 19 residual blocks) pretrained on the same
# two-month set as slhi2_256 / slhi2_384, then 600 recipe updates. Clean comparisons: prior vs slhi2_256 /
# slhi2_384; arm vs REHEARSE_NOBN_F (1128) / WIDE384 (1149). Runs after run_four_months.sh (waits on its
# marker), never concurrently on the GPU.
# Claude's predictions: slhi2_256x20 held-out top-1 0.475-0.48 (i.e. also ~null at this data), ladder
# 970-1020; DEEP20 at 600 within +-40 of WIDE384 — if depth matters for the gift chains it should show
# in the audit first: gifts/100 vs 1320 below 6.5 (WIDE384 7.4, CONTROL600 7.0).
set -e
cd "$(dirname "$0")/../.."
until grep -q "FOUR MONTHS all done\|Traceback" experiments/human-pretraining/run_four_months.log 2>/dev/null; do sleep 300; done
PY=.venv/bin/python
PRIOR256=experiments/human-pretraining/slhi2_256
PRIOR=experiments/human-pretraining/slhi2_256x20; mkdir -p $PRIOR
echo "=== SLHI2_256x20 start $(date +%H:%M:%S)"
$PY -m scripts.pretrain_human --out $PRIOR --num-filters 256 --num-blocks 20 --epochs 2 --eval-every 500 --eval-limit 2048 --train data/games/human_hi2_train.npz --eval data/games/human_hi2_eval.npz 2>&1 | grep -E "final|saved|Traceback|Error|device" | cut -c1-300
$PY -m scripts.eval_checkpoint_puzzles $PRIOR --out $PRIOR/puzzles_m1.json 2>&1 | tail -1
$PY -m scripts.eval_games $PRIOR --games 40 --seed 0 --out $PRIOR/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
echo "=== SLHI2_256x20 done $(date +%H:%M:%S)"
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=pfsp opponent_pool_size=12"
ARM=DEEP20; OUT=experiments/width/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$PRIOR opponent_prior=$PRIOR ${=RECIPE} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "pool", round(x.get("pool_score") or 0, 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM done $(date +%H:%M:%S)"
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $PRIOR --elos 1320 1400 --games 100 --movetime 0.02 --out $PRIOR/elo_long.json 2>&1 | grep -E "^Elo|UCI"
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR256 SLHI2_384=experiments/human-pretraining/slhi2_384 SLHI2_256x20=$PRIOR WIDE384=experiments/width/WIDE384 DEEP20=$OUT CONTROL600=experiments/width/CONTROL600 --games 100 --seed 25 --workers 1 --out experiments/win-matrix/matrix_deep20.json 2>&1 | grep -v OMP
echo "=== DEPTH20 all done $(date +%H:%M:%S)"
