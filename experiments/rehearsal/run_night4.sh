#!/bin/zsh
# Night 4, 2026-09-22/23. REHEARSE_NOBN (rehearsal 0.5, lr decay, BatchNorm statistics frozen) ran 600
# updates with no alarm, human_top1 0.474 (prior 0.481), prior_score 0.71-0.73, grad norm flat ~1.0:
# the per-rollout BN refresh was the amplifier of every 150-250 break. But its per-update KL fell to
# 0.002 by 250 (lr 2.5e-5), so it may simply have stopped moving. Two arms, 600 guarded updates:
#   NOBN_PLAIN       -- bn_refresh false, NO rehearsal, lr decay: does freezing BN alone stop the break
#                       (and does forgetting return)?
#   REHEARSE_NOBN_F  -- bn_refresh false, rehearsal 0.5, FLAT lr 1e-4: does learning continue past 150
#                       without breaking when the steps are not shrunk?
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 bn_refresh=false"
for ARM in NOBN_PLAIN REHEARSE_NOBN_F; do
  if [[ $ARM == NOBN_PLAIN ]]; then EXTRA="rehearsal_coef=0 lr_decay_interval=100 lr_decay_factor=0.5 min_lr=0.000025"; else EXTRA="rehearsal_coef=0.5 min_lr=0.0001"; fi
  OUT=experiments/rehearsal/$ARM; mkdir -p $OUT
  echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
  $PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-300 || true
  $PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3), "clip", round(x.get("mean_clip_fraction") or 0, 2), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
  $PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
  $PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --games 20 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|1320"
  echo "=== $ARM done $(date +%H:%M:%S)"
done
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR REHEARSE_NOBN=experiments/rehearsal/REHEARSE_NOBN NOBN_PLAIN=experiments/rehearsal/NOBN_PLAIN REHEARSE_NOBN_F=experiments/rehearsal/REHEARSE_NOBN_F --games 100 --seed 20 --workers 1 --out experiments/win-matrix/matrix_rehearse_night4.json 2>&1 | grep -v OMP
echo "=== REHEARSE NIGHT4 all done $(date +%H:%M:%S)"
