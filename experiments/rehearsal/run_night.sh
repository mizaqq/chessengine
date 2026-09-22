#!/bin/zsh
# Night 2026-09-22 -> 23. REHEARSE held human_top1 (0.46 at 100 vs 0.42 unanchored) and then PPO
# destabilised from update 150 (per-update KL 0.05, rehearsal CE rising while trained on, entropy
# rising) — the signature of every arm with a second gradient term. lr decay was the one dial that
# postponed every collapse (DECAY: alarm 600 vs 300). Two arms, 600 guarded updates each:
#   REHEARSE_D  -- rehearsal 0.5 + lr halves every 100 to 2.5e-5
#   REHEARSE_C1 -- rehearsal 1.0 + the same schedule (coefficient dose)
# grad_norm is now logged per update. Then evals, ladder, 200-game matrix vs prior / DECAY / ZD.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 lr_decay_interval=100 lr_decay_factor=0.5 min_lr=0.000025"
for ARM in REHEARSE_D REHEARSE_C1; do
  if [[ $ARM == REHEARSE_D ]]; then EXTRA="rehearsal_coef=0.5"; else EXTRA="rehearsal_coef=1.0"; fi
  OUT=experiments/rehearsal/$ARM; mkdir -p $OUT
  echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
  $PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-300 || true
  $PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
  $PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
  $PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
  $PY -m scripts.blunder_audit $OUT self=$OUT --games 20 --seed 1 --out experiments/blunder-audit/$ARM.json 2>&1 | grep -v OMP
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --games 20 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|1320"
  echo "=== $ARM done $(date +%H:%M:%S)"
done
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR DECAY=experiments/width/DECAY ZD=experiments/anchor/ZD REHEARSE_D=experiments/rehearsal/REHEARSE_D REHEARSE_C1=experiments/rehearsal/REHEARSE_C1 --games 100 --seed 17 --workers 1 --out experiments/win-matrix/matrix_rehearse_night.json 2>&1 | grep -v OMP
echo "=== REHEARSE NIGHT all done $(date +%H:%M:%S)"
