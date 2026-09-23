#!/bin/zsh
# Data run, planned 2026-09-23 for the night of 2026-09-24 (owner: "okay agreed on your decision" — more
# human data before more depth). The prior curve has not bent: 2.85M -> 5.70M high-Elo positions gave
# mate-in-1 0.47 -> 0.63 and 104-28 in games with zero RL, while width at fixed data was null twice.
# Pipeline (each streamed month ~30 min, the merge minutes, 256x10 on 11.4M positions x 2 epochs ~2.6 h,
# 600 RL updates ~2 h, ladder ~1 h; ~7 h in all):
#   1. stream 2026-06 and 2026-05 (Elo >= 2000, 3M positions each, 8 per game) -> human_hi06 / human_hi05
#   2. merge with the two-month set -> human_hi4_train / human_hi4_eval (~11.4M positions)
#   3. slhi4_256: same pretraining settings as slhi2_256 (2 epochs, batch 256, lr 1e-3, value weight 0.01)
#   4. DATA4_256: 600 guarded updates from slhi4_256 with the recipe used for WIDE384 (bn_refresh false,
#      rehearsal 0.5, flat lr 1e-4, pfsp 12, guards). human_eval stays on human_hi2_eval.npz and the
#      rehearsal file on the hi2 subset so human_top1 / reh_ce stay comparable with every earlier run
#      (hi2_eval is disjoint from every training file; the new months' own eval split is separate).
#   5. audit + 400-game ladders for prior and arm, five-way matrix.
# Claude's predictions: slhi4_256 held-out top-1 (hi4 eval) 0.48-0.49, ladder 1000-1050 (slhi2_256 965);
# DATA4_256 at 600 beats REHEARSE_NOBN_F's 1128 by 50-100, ahead of WIDE384 if width alone gave < 50.
# Launch outside the sandbox (download + GPU); do not start while run_night_384.sh is running.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for M in 2026-06 2026-05; do
  P=human_hi${M#2026-}
  echo "=== prepare $M start $(date +%H:%M:%S)"
  $PY -m scripts.prepare_games --stream --month $M --min-elo 2000 --positions 3000000 --prefix $P --midgame-out midgame_starts_hi${M#2026-}.csv 2>&1 | grep -v OMP | grep -E "games|scanned|wrote|Traceback|Error"
done
echo "=== merge $(date +%H:%M:%S)"
$PY -m scripts.merge_npz --out data/games/human_hi4_train.npz data/games/human_hi2_train.npz data/games/human_hi06_train.npz data/games/human_hi05_train.npz
$PY -m scripts.merge_npz --out data/games/human_hi4_eval.npz data/games/human_hi2_eval.npz data/games/human_hi06_eval.npz data/games/human_hi05_eval.npz
PRIOR=experiments/human-pretraining/slhi4_256; mkdir -p $PRIOR
echo "=== SLHI4_256 start $(date +%H:%M:%S)"
$PY -m scripts.pretrain_human --out $PRIOR --num-filters 256 --num-blocks 10 --epochs 2 --eval-every 500 --eval-limit 2048 --train data/games/human_hi4_train.npz --eval data/games/human_hi4_eval.npz 2>&1 | grep -E "final|saved|Traceback|Error|device" | cut -c1-300
$PY -m scripts.eval_checkpoint_puzzles $PRIOR --out $PRIOR/puzzles_m1.json 2>&1 | tail -1
$PY -m scripts.eval_checkpoint_puzzles $PRIOR --eval data/puzzles/mate_in_2_eval.csv --out $PRIOR/puzzles_m2.json 2>&1 | tail -1
$PY -m scripts.eval_games $PRIOR --games 40 --seed 0 --out $PRIOR/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_human $PRIOR --positions data/games/human_hi2_eval.npz --limit 6000 --out $PRIOR/human_hi2.json 2>&1 | tail -1 || true
echo "=== SLHI4_256 done $(date +%H:%M:%S)"
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=pfsp opponent_pool_size=12"
ARM=DATA4_256; OUT=experiments/human-pretraining/$ARM; mkdir -p $OUT
echo "=== $ARM start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$PRIOR opponent_prior=$PRIOR ${=RECIPE} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "human_kl", round(x.get("human_kl_prior") or 0, 3), "prior_score", round(x["prior_score"], 2), "pool", round(x.get("pool_score") or 0, 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "reh_ce", round(x.get("mean_rehearsal_ce") or 0, 3), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
$PY -m scripts.eval_games $OUT --games 40 --seed 0 --out $OUT/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
$PY -m scripts.eval_finishes $OUT --out $OUT/finishes.json 2>&1 | grep finish_rate
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM done $(date +%H:%M:%S)"
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $PRIOR --elos 1320 1400 --games 100 --movetime 0.02 --out $PRIOR/elo_long.json 2>&1 | grep -E "^Elo|UCI"
$PY -m scripts.eval_matrix SLHI2_256=experiments/human-pretraining/slhi2_256 SLHI4_256=$PRIOR PFSP_NOBN=experiments/opponent/PFSP_NOBN WIDE384=experiments/width/WIDE384 DATA4_256=$OUT --games 100 --seed 24 --workers 1 --out experiments/win-matrix/matrix_data4.json 2>&1 | grep -v OMP
echo "=== FOUR MONTHS all done $(date +%H:%M:%S)"
