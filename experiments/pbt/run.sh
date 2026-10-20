#!/bin/zsh
# Small population-based training (change pbt-small, 2026-10-20; owner: "a"; Jaderberg et al. 2017).
#   ./run.sh PBT      4 members at 16 boards from R0, 12 rounds of 50 updates; fitness = 200 games vs R0L after each
#                     round; the lowest copies the highest when the gap is >= 0.05, then perturbs lr / entropy_coef /
#                     mmd_alpha by 0.8 or 1.2.
#   ./run.sh CONTROL  the same 4 starting settings and segments, no exploit/explore (random search); scored in the
#                     last round only.
#   ./run.sh FINAL    each arm's best member by its last score: ladders at seeds 0 and 1, and 400 games between them.
# "Worked": a ladder gap above 30 at both seeds, or >= 0.54 head to head.
# Claude's expectation: level with the control, 2-4 copies, the lr drift too small to read. Owner's prediction: optional.
# Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/pbt
ARM=${1:?usage: run.sh PBT | CONTROL | FINAL}
RECIPE="target_kl=0.02 rehearsal_coef=0 bn_refresh=false gae_lambda=0.95 human_eval_positions=6000 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 opponent_pool_sampling=uniform opponent_pool_size=4 num_envs=16 puzzle_boards=3 finish_boards=4 midgame_boards=5 opponent_pool_boards=5"
COMMON="--start experiments/anchoring/R0 --reference experiments/anchoring/R0L --prior experiments/human-pretraining/slhi4_256 --seed 0"
if [[ $ARM == PBT ]]; then
  echo "=== PBT start $(date +%H:%M:%S)"; $PY -m scripts.pbt --out $D/PBT ${=COMMON} --set ${=RECIPE} 2>&1 | grep -E "^round|Error|Traceback"; echo "=== PBT done $(date +%H:%M:%S)"
elif [[ $ARM == CONTROL ]]; then
  echo "=== CONTROL start $(date +%H:%M:%S)"; $PY -m scripts.pbt --out $D/CONTROL ${=COMMON} --control --set ${=RECIPE} 2>&1 | grep -E "^round|Error|Traceback"; echo "=== CONTROL done $(date +%H:%M:%S)"
elif [[ $ARM == FINAL ]]; then
  best() { $PY -c "import json; m=json.load(open('$D/$1/pbt_log.json'))['rounds'][-1]['members']; print(max(m, key=lambda x: x['score'])['dir'])"; }
  P=$(best PBT); C=$(best CONTROL); echo "best PBT $P  best CONTROL $C"
  for X in $P $C; do
    OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $X --elos 1320 1400 --games 100 --movetime 0.02 --seed 0 --out $X/elo.json 2>&1 | grep -E "^Elo"
    OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $X --elos 1320 1400 --games 100 --movetime 0.02 --seed 1 --out $X/elo_seed1.json 2>&1 | grep -E "^Elo"
  done
  $PY -m scripts.eval_matrix PBT=$P CONTROL=$C --games 200 --seed 109 --workers 1 --out $D/matrix_FINAL.json 2>&1 | grep -v OMP
  echo "=== FINAL done $(date +%H:%M:%S)"
else echo "unknown arm $ARM"; exit 1; fi
