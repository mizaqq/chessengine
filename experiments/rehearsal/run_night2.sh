#!/bin/zsh
# Night 2, 2026-09-22. REHEARSE_D / REHEARSE_C1 destabilised at 150-200 with the lr already halved
# (5e-5 -> 2.5e-5): pre-clip grad norm 1.0 -> 1.5 -> 2.5 -> 4.0, rehearsal CE rising while trained
# on, game entropy rising. Step size is not the cause; a gradient term grows. Suspects that the
# 100-update probes could not see: the value loss on the shared trunk (MSE ~0.9, coef 1.0) and the
# entropy bonus (entropy rose 0.35 -> 0.64 as it broke). Two arms, rehearsal 0.5 + lr decay as
# REHEARSE_D, 600 guarded updates:
#   REHEARSE_V01  -- value_coef 0.1
#   REHEARSE_ENT0 -- entropy_coef 0
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 lr_decay_interval=100 lr_decay_factor=0.5 min_lr=0.000025"
for ARM in REHEARSE_V01 REHEARSE_ENT0; do
  if [[ $ARM == REHEARSE_V01 ]]; then EXTRA="value_coef=0.1"; else EXTRA="entropy_coef=0"; fi
  OUT=experiments/rehearsal/$ARM; mkdir -p $OUT
  echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
  $PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-300 || true
  $PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "vloss", round(x.get("mean_value_loss") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
  $PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
  $PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --games 20 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|1320"
  echo "=== $ARM done $(date +%H:%M:%S)"
done
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR REHEARSE_D=experiments/rehearsal/REHEARSE_D REHEARSE_V01=experiments/rehearsal/REHEARSE_V01 REHEARSE_ENT0=experiments/rehearsal/REHEARSE_ENT0 --games 100 --seed 18 --workers 1 --out experiments/win-matrix/matrix_rehearse_night2.json 2>&1 | grep -v OMP
echo "=== REHEARSE NIGHT2 all done $(date +%H:%M:%S)"
