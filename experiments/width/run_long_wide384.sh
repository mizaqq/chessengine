#!/bin/zsh
# Width ceiling test, 2026-09-24 (owner: "we also cannot stop the width testing on just pre-training. If
# the values are the same it just confirms they do not degrade but they might improve above current
# maximum without collapsing"). WIDE384 had 600 updates (1149) against CONTROL600's 2,100 (1251). Continue
# WIDE384 by +1,500 so both lines stand at 2,100 updates; recipe as CONTROL600 (uniform pool of 4, no
# referee, no pfsp), optimizer restored. Runs after run_depth20.sh (waits on its marker).
# Claude's prediction: LONG_WIDE384 at 2,100 lands 1230-1290 — level with CONTROL600, i.e. width raises
# the ceiling by at most the noise band; above 1300 would mean a higher ceiling. Gifts/100 vs 1320: 6-7.
set -e
cd "$(dirname "$0")/../.."
until grep -q "DEPTH20 all done\|Traceback" experiments/width/run_depth20.log 2>/dev/null; do sleep 300; done
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_384
START=experiments/width/WIDE384
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=1500"
ARM=LONG_WIDE384; OUT=experiments/width/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S) (WIDE384 + 1500, uniform pool)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x and x["episode"] % 100 == 0:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "pool", round(x.get("pool_score") or 0, 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM done $(date +%H:%M:%S)"
$PY -m scripts.eval_matrix SLHI2_384=$PRIOR WIDE384=$START LONG_WIDE384=$OUT CONTROL600=experiments/width/CONTROL600 --games 100 --seed 26 --workers 1 --out experiments/win-matrix/matrix_long_wide384.json 2>&1 | grep -v OMP
echo "=== LONG_WIDE384 all done $(date +%H:%M:%S)"
