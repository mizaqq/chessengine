#!/bin/zsh
# Long anchoring test (2026-10-02; owner: "Okay agreed on recomendations"). Does R0 keep climbing without
# rehearsal, or turn over once entropy sits at ~0.2? Same-length control from the rehearsed arm.
#   ./run_long.sh R0L    R0 + 1200, rehearsal 0
#   ./run_long.sh R05L   R05 + 1200, rehearsal 0.5 (control: plain extra training of the anchored recipe)
# gae_lambda 0.95 is now the yaml default. After both: match_long.sh (400 games per pairing).
# Owner's prediction: not asked (optional). Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run_long.sh R0L|R05L}
PRIOR=experiments/human-pretraining/slhi4_256
D=experiments/anchoring
OUT=$D/$ARM; mkdir -p $OUT
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 bn_refresh=false min_lr=0.0001 max_updates=1200 opponent_pool_sampling=uniform opponent_pool_size=4 opponent_pool_boards=5 gae_lambda=0.95"
if [[ $ARM == R0L ]]; then START=$D/R0; X="rehearsal_coef=0"
elif [[ $ARM == R05L ]]; then START=$D/R05; X="rehearsal_coef=0.5"
else echo "unknown arm $ARM"; exit 1; fi

echo "=== $ARM train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=X} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "EV", round(x.get("mean_value_explained_variance") or 0, 2), "human_top1", round(x.get("human_top1") or 0, 3),
              "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "pool", round(x.get("pool_score") or 0, 2),
              "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM all done $(date +%H:%M:%S)"
