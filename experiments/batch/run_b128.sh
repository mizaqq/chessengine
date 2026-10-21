#!/bin/zsh
# Batch doubled again (2026-10-12; owner: "we can continue" after the B128 proposal). B64 (64 boards) lifted the plateau
# from ~1360 to ~1400; does 128 lift it again or flatten?
#   ./run_b128.sh B128      B64 + 600 with 128 boards (every board role x8 of the 16-board layout: puzzle 24, finishing 32,
#                           mid-game 40, pool 40), ~8k plies per update, rehearsal 0, gae_lambda 0.95, lr unchanged.
#                           Evaluations: gift audit, ladder, 400 games each vs B64 and B64L.
#                           Reading: >= 0.54 vs B64 -> the batch lever still has room; ~0.50 -> it has flattened.
#   ./run_b128.sh B128LR5   B128's recipe at learning_rate = min_lr = 5e-5 (2026-10-21, owner: "yes"; what the small PBT
#                           population drifted to). Ladders at seeds 0, 1 and 2; 400 games vs B128.
#                           Reading: a ladder mean clearly above B128's ~1466 -> lower lr is a lever at 128 boards too.
#   ./run_b128.sh SMOKE128  the same for 5 updates into $TMPDIR, no evaluations (memory and time per update).
# Owner's prediction: not asked (optional). Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file
# while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run_b128.sh B128|B128LR5|SMOKE128}
START=experiments/batch/B64
PRIOR=experiments/human-pretraining/slhi4_256
D=experiments/batch
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_coef=0 bn_refresh=false min_lr=0.0001 opponent_pool_sampling=uniform opponent_pool_size=4 gae_lambda=0.95"
LAYOUT="num_envs=128 puzzle_boards=24 finish_boards=32 midgame_boards=40 opponent_pool_boards=40"
LR=""
if [[ $ARM == B128 ]]; then OUT=$D/B128; N=600
elif [[ $ARM == B128LR5 ]]; then OUT=$D/B128LR5; N=600; LR="learning_rate=0.00005 min_lr=0.00005"
elif [[ $ARM == SMOKE128 ]]; then OUT=${TMPDIR:-/tmp}/b128_smoke; N=5
else echo "unknown arm $ARM"; exit 1; fi
mkdir -p $OUT

echo "=== $ARM train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=$N ${=LR} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x or "$ARM" == "SMOKE128":
        print("$ARM", x["episode"], "EV", round(x.get("mean_value_explained_variance") or 0, 2), "human_top1", round(x.get("human_top1") or 0, 3),
              "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x.get("prior_score") or 0, 2), "pool", round(x.get("pool_score") or 0, 2),
              "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2),
              "games", x.get("total_games"))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"
[[ $ARM == SMOKE128 ]] && exit 0
if [[ $ARM == B128LR5 ]]; then
  for S in 0 1 2; do OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed $S --out $OUT/elo_seed$S.json 2>&1 | grep -E "^Elo|UCI"; done
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $D/B128 --elos 1320 1400 --games 100 --movetime 0.02 --seed 2 --out $D/B128/elo_seed2.json 2>&1 | grep -E "^Elo"
  $PY -m scripts.eval_matrix B128=$D/B128 B128LR5=$OUT --games 200 --seed 113 --workers 1 --out $D/matrix_B128LR5.json 2>&1 | grep -v OMP
  echo "=== $ARM all done $(date +%H:%M:%S)"; exit 0
fi
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
MATCH="B64=$START B64L=$D/B64L B128=$OUT"
$PY -m scripts.eval_matrix ${=MATCH} --games 200 --seed 83 --workers 1 --out $D/matrix_$ARM.json 2>&1 | grep -v OMP
echo "=== $ARM all done $(date +%H:%M:%S)"
