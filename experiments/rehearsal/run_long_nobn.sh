#!/bin/zsh
# LONG_NOBN, night 2026-09-23 03:00. REHEARSE_NOBN_F (frozen BN, rehearsal 0.5, flat lr 1e-4) ran 600
# updates with no break and was still improving (prior_score 0.62 -> 0.83, KL steady 0.006-0.01).
# Now that runs do not collapse, a longer run is meaningful (owner: "We will change to bigger runs
# later"). Continue REHEARSE_NOBN_F for +900 updates with the optimizer state restored; same guards.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
START=experiments/rehearsal/REHEARSE_NOBN_F
COMMON="init_from=$START opponent_prior=$PRIOR max_updates=900 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001"
ARM=LONG_NOBN; OUT=experiments/rehearsal/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S) (continuation of REHEARSE_NOBN_F, +900)"
$PY -m scripts.run_experiment --out $OUT --set ${=COMMON} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM done $(date +%H:%M:%S)"
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR REHEARSE_NOBN_F=$START LONG_NOBN=$OUT --games 100 --seed 21 --workers 1 --out experiments/win-matrix/matrix_long_nobn.json 2>&1 | grep -v OMP
echo "=== LONG_NOBN all done $(date +%H:%M:%S)"
