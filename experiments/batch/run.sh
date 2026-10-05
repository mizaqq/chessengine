#!/bin/zsh
# Bigger batch (2026-10-05; owner: "okay, agreed"). OpenAI Five (Berner et al. 2019): "increasing the batch size
# speeds up training through the regime we tested, up to batches of millions of observations"; ours is ~1k plies.
#   ./run.sh B64     R0 + 600 with 64 boards (every board role x4: puzzle 12, finishing 16, mid-game 20, pool 20),
#                    ~4,096 plies per update, rehearsal 0, gae_lambda 0.95. Same 4 PPO minibatches (each 4x larger),
#                    lr unchanged (OpenAI Five did not retune it either). Compared with R0L (R0 + 1200 at 16 boards,
#                    half B64's plies): ladder and 400 games head to head.
#   ./run.sh B64L    B64 + 600, same layout (2026-10-05, owner: "a"): does it keep climbing past 1401?
#   ./run.sh SMOKE   the same for 5 updates into $TMPDIR, no evaluations (time per update).
# Owner's prediction: not asked (optional). Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run.sh B64|B64L|SMOKE}
START=experiments/anchoring/R0
PRIOR=experiments/human-pretraining/slhi4_256
D=experiments/batch
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_coef=0 bn_refresh=false min_lr=0.0001 opponent_pool_sampling=uniform opponent_pool_size=4 gae_lambda=0.95"
LAYOUT="num_envs=64 puzzle_boards=12 finish_boards=16 midgame_boards=20 opponent_pool_boards=20"
if [[ $ARM == B64 ]]; then OUT=$D/B64; N=600
elif [[ $ARM == B64L ]]; then OUT=$D/B64L; N=600; START=$D/B64
elif [[ $ARM == SMOKE ]]; then OUT=${TMPDIR:-/tmp}/b64_smoke; N=5
else echo "unknown arm $ARM"; exit 1; fi
mkdir -p $OUT

echo "=== $ARM train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=$N 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x or "$ARM" == "SMOKE":
        print("$ARM", x["episode"], "EV", round(x.get("mean_value_explained_variance") or 0, 2), "human_top1", round(x.get("human_top1") or 0, 3),
              "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x.get("prior_score") or 0, 2), "pool", round(x.get("pool_score") or 0, 2),
              "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2),
              "games", x.get("total_games"))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"
[[ $ARM == SMOKE ]] && exit 0
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
if [[ $ARM == B64L ]]; then MATCH="B64=$D/B64 R0L=experiments/anchoring/R0L B64L=$OUT"; else MATCH="R0=$START R0L=experiments/anchoring/R0L B64=$OUT"; fi
$PY -m scripts.eval_matrix ${=MATCH} --games 200 --seed 59 --workers 1 --out $D/matrix_$ARM.json 2>&1 | grep -v OMP
echo "=== $ARM all done $(date +%H:%M:%S)"
