#!/bin/zsh
# Arm REHEARSE (change rehearsal-ppo; owner 2026-09-22: "ok continue"). LONG256X's recipe plus
# InstructGPT's PPO-ptx: every minibatch step adds 0.5 x CE(human move) on 256 human positions
# drawn from a 400k-row subset of the SL training split. The forgetting dial human_top1 /
# human_kl_prior is evaluated on 6,000 fixed held-out positions at every evaluation.
# Then evals, ladder (40 games/level), 200-game matrix vs the prior, DECAY and ZD.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000"
ARM=REHEARSE; EXTRA="rehearsal_coef=0.5 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256"
OUT=experiments/rehearsal/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
$PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3))
PYEOF
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
$PY -m scripts.blunder_audit $OUT self=$OUT --games 20 --seed 1 --out experiments/blunder-audit/$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --games 20 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|1320"
echo "=== $ARM done $(date +%H:%M:%S)"
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR DECAY=experiments/width/DECAY ZD=experiments/anchor/ZD REHEARSE=$OUT --games 100 --seed 16 --workers 1 --out experiments/win-matrix/matrix_rehearse.json 2>&1 | grep -v OMP
echo "=== REHEARSE all done $(date +%H:%M:%S)"
