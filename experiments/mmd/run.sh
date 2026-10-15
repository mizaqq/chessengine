#!/bin/zsh
# Moving-magnet regulariser (change mmd-magnet, 2026-10-13; owner: "okay go b", "y"; Sokota et al. 2023).
#   ./run.sh SMOKE [alpha]      15 updates from B64 at 64 boards into $TMPDIR, log every update (entropy, KL stops,
#                               magnet_kl). Compare: coef-0 smoke from B64 had entropy 0.150 -> 0.144, no KL stops.
#   ./run.sh MMD64              B64 + 600 at 64 boards with the magnet; gift audit (seed 2, 40/colour), ladders seeds
#                               0 and 1, 400 games vs B64L and B64.
#   ./run.sh MMD64S2            confirmation (owner 2026-10-14: "1"): MMD64 with training seed 43 instead of the default
#                               42; ladders at seeds 0 and 1, 400 games vs B64L and MMD64.
#   ./run.sh MMD128             does MMD stack with the batch? (owner 2026-10-15: "1"): B64 + 600 at 128 boards with the
#                               magnet (B128's layout); ladders at seeds 0 and 1, 400 games vs B128 and MMD64.
#                               Control: B128 (ladder 1451 / 1481). Stacks if the ladder mean is > B128's (~1466) + 30.
#   ./run.sh EXPLOIT NAME DIR   a fresh copy of DIR trains 200 updates on 64 boards, all against frozen DIR (no
#                               snapshots); its pool_score over the last 50 updates measures DIR's exploitability.
# Control: B64L (B64 + 600 at 64 boards; ladder 1391 / 1414). "Worked": ladder mean > B64L + 30 with h2h >= 0.50, or
# h2h >= 0.54; "less exploitable": exploiter score >= 0.05 lower than against B64L.
# Claude's expectation: level ladder, slightly less exploitable, slightly higher entropy. Owner's prediction: optional.
# Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run.sh SMOKE [alpha] | MMD64 | EXPLOIT NAME DIR}
START=experiments/batch/B64
PRIOR=experiments/human-pretraining/slhi4_256
D=experiments/mmd
MMD_ALPHA=0.05
BASE="target_kl=0.02 rehearsal_coef=0 bn_refresh=false min_lr=0.0001 gae_lambda=0.95 human_eval_positions=6000"
RECIPE="$BASE stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 opponent_pool_sampling=uniform opponent_pool_size=4"
LAYOUT="num_envs=64 puzzle_boards=12 finish_boards=16 midgame_boards=20 opponent_pool_boards=20"
show() {
$PY - "$1" "$2" <<'PYEOF'
import json, sys
out, arm = sys.argv[1], sys.argv[2]
d = json.load(open(f"{out}/run.json"))
print("time per update", round(d["elapsed_s"] / len(d["losses"]), 1))
for x in d["logs"]:
    if arm == "SMOKE" or x["episode"] % 50 == 0:
        r = lambda k, n=3: None if x.get(k) is None else round(x[k], n)
        print(arm, x["episode"], "magnet_kl", r("magnet_kl", 4), "entropy", r("mean_entropy_normalized_game"), "kl", r("mean_approx_kl", 4),
              "kl_stop", r("mean_kl_stop", 2), "gnorm", r("mean_grad_norm", 2), "pool", r("pool_score"), "human_top1", r("human_top1"),
              "prior_score", r("prior_score", 2))
PYEOF
}
if [[ $ARM == SMOKE ]]; then
  OUT=${TMPDIR:-/tmp}/mmd_smoke; rm -rf $OUT; mkdir -p $OUT
  $PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=15 mmd_alpha=${2:-$MMD_ALPHA} log_interval=1 2>&1 | grep -E "done in|Traceback|Error" | cut -c1-120 || true
  show $OUT SMOKE; exit 0
elif [[ $ARM == EXPLOIT ]]; then
  NAME=${2:?name}; TARGET=${3:?dir}; OUT=$D/EXPLOIT_$NAME; mkdir -p $OUT
  echo "=== EXPLOIT $NAME start $(date +%H:%M:%S)"
  $PY -m scripts.run_experiment --out $OUT --set init_from=$TARGET opponent_prior=$TARGET ${=BASE} num_envs=64 puzzle_boards=0 finish_boards=0 midgame_boards=0 opponent_pool_boards=64 opponent_pool_size=0 max_updates=200 resume_optimizer=false 2>&1 | grep -E "done in|Traceback|Error" | cut -c1-120 || true
  show $OUT EXPLOIT
  $PY -c "import json; L=[x['pool_score'] for x in json.load(open('$OUT/run.json'))['logs'] if x.get('pool_score') is not None]; print('EXPLOIT $NAME pool_score last 50 updates', round(sum(L[-5:])/len(L[-5:]),3), 'first 50', round(sum(L[:5])/len(L[:5]),3))"
  echo "=== EXPLOIT $NAME done $(date +%H:%M:%S)"; exit 0
elif [[ $ARM == MMD64S2 ]]; then
  OUT=$D/MMD64S2; mkdir -p $OUT
  echo "=== MMD64S2 train start $(date +%H:%M:%S) alpha $MMD_ALPHA seed 43"
  $PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=600 mmd_alpha=$MMD_ALPHA seed=43 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
  show $OUT MMD64S2
  echo "=== MMD64S2 train done $(date +%H:%M:%S)"
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 0 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 1 --out $OUT/elo_seed1.json 2>&1 | grep -E "^Elo|UCI"
  $PY -m scripts.eval_matrix B64L=experiments/batch/B64L MMD64=$D/MMD64 MMD64S2=$OUT --games 200 --seed 103 --workers 1 --out $D/matrix_MMD64S2.json 2>&1 | grep -v OMP
  echo "=== MMD64S2 all done $(date +%H:%M:%S)"; exit 0
elif [[ $ARM == MMD128 ]]; then
  OUT=$D/MMD128; mkdir -p $OUT
  L128="num_envs=128 puzzle_boards=24 finish_boards=32 midgame_boards=40 opponent_pool_boards=40"
  echo "=== MMD128 train start $(date +%H:%M:%S) alpha $MMD_ALPHA"
  $PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=L128} max_updates=600 mmd_alpha=$MMD_ALPHA 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
  show $OUT MMD128
  echo "=== MMD128 train done $(date +%H:%M:%S)"
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 0 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 1 --out $OUT/elo_seed1.json 2>&1 | grep -E "^Elo|UCI"
  $PY -m scripts.eval_matrix B128=experiments/batch/B128 MMD64=$D/MMD64 MMD128=$OUT --games 200 --seed 107 --workers 1 --out $D/matrix_MMD128.json 2>&1 | grep -v OMP
  echo "=== MMD128 all done $(date +%H:%M:%S)"; exit 0
elif [[ $ARM != MMD64 ]]; then echo "unknown arm $ARM"; exit 1; fi
OUT=$D/MMD64; mkdir -p $OUT
echo "=== MMD64 train start $(date +%H:%M:%S) alpha $MMD_ALPHA"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=600 mmd_alpha=$MMD_ALPHA 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
show $OUT MMD64
echo "=== MMD64 train done $(date +%H:%M:%S)"
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine MMD64=$OUT --elo 1320 --games 40 --seed 2 --out experiments/blunder-audit/engine_1320_MMD64.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 0 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 1 --out $OUT/elo_seed1.json 2>&1 | grep -E "^Elo|UCI"
$PY -m scripts.eval_matrix B64=$START B64L=experiments/batch/B64L MMD64=$OUT --games 200 --seed 101 --workers 1 --out $D/matrix_MMD64.json 2>&1 | grep -v OMP
echo "=== MMD64 all done $(date +%H:%M:%S)"
