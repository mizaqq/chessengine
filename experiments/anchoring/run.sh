#!/bin/zsh
# Anchoring test (2026-10-02; owner: "we want to be better than human ... Lets run the anchoring").
# Rehearsal (PPO-ptx, rehearsal_coef) pulls the policy toward human moves every update. It was added to stop
# forgetting, but it may also cap the policy near human play. Three arms from L95 (gae_lambda 0.95, 1340):
#   ./run.sh R05   L95 + 600, rehearsal 0.5 (today's recipe, the control)
#   ./run.sh R02   L95 + 600, rehearsal 0.2
#   ./run.sh R0    L95 + 600, no rehearsal (2026-09-23 NOBN_PLAIN without it: human_top1 0.41, entropy 0.26,
#                  strength within noise of the rehearsed arm, from a much weaker start)
# Evaluations: 400 games head to head (R02 and R0 vs R05 and vs L95), gift audit, 400-game ladder.
# The ±0.07 noise of a 200-game match (2026-10-01) is why the matches are 400 games.
# Owner's prediction: not asked (optional). Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run.sh R05|R02|R0}
START=experiments/baseline-spar/L95
PRIOR=experiments/human-pretraining/slhi4_256
D=experiments/anchoring
OUT=$D/$ARM; mkdir -p $OUT
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=uniform opponent_pool_size=4 opponent_pool_boards=5 gae_lambda=0.95"
if [[ $ARM == R05 ]]; then X="rehearsal_coef=0.5"
elif [[ $ARM == R02 ]]; then X="rehearsal_coef=0.2"
elif [[ $ARM == R0 ]]; then X="rehearsal_coef=0"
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
