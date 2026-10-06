#!/bin/zsh
# Task 2.3 of change awr-pretraining: AWR1 met the rule (0.55 vs BC1 over 400 games), so the RL recipe runs from
# both priors and the ladders and the match are compared. Does the offline-RL edge survive RL?
#   ./run_rl.sh RLBC    BC1 + 600 RL updates
#   ./run_rl.sh RLAWR   AWR1 + 600 RL updates
# Recipe for a run from a prior: 64 boards (B64 layout), gae_lambda 0.95, rehearsal 0.5 (anchor while weak), frozen
# BN; each run's own start is its opponent prior (pool member and alarm reference).
# After both: 400 games RLBC vs RLAWR. Wrapped in caffeinate -i (the Mac slept overnight on 2026-10-05).
# Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run_rl.sh RLBC|RLAWR|MATCH}
D=experiments/offline-rl
if [[ $ARM == MATCH ]]; then
  $PY -m scripts.eval_matrix RLBC=$D/RLBC RLAWR=$D/RLAWR --games 200 --seed 67 --workers 1 --out $D/matrix_rl.json 2>&1 | grep -v OMP
  exit 0
fi
if [[ $ARM == RLBC ]]; then START=$D/BC1; elif [[ $ARM == RLAWR ]]; then START=$D/AWR1; else echo "unknown arm $ARM"; exit 1; fi
OUT=$D/$ARM; mkdir -p $OUT
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=uniform opponent_pool_size=4 gae_lambda=0.95"
LAYOUT="num_envs=64 puzzle_boards=12 finish_boards=16 midgame_boards=20 opponent_pool_boards=20"
echo "=== $ARM train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$START ${=RECIPE} ${=LAYOUT} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x and x["episode"] % 100 == 0:
        print("$ARM", x["episode"], "EV", round(x.get("mean_value_explained_variance") or 0, 2), "human_top1", round(x.get("human_top1") or 0, 3),
              "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2),
              "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM all done $(date +%H:%M:%S)"
