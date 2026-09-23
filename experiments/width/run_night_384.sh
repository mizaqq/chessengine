#!/bin/zsh
# Night 2026-09-23/24: a wider network (owner: "lets make a night run with wider network ... then the
# best of current results on it"). AlphaZero's chess network (Silver et al. 2017 preprint, "identical to
# AlphaGo Zero"; AlphaGo Zero Methods p.27): one conv block + 19 residual blocks, 256 filters 3x3 — same
# width as ours, twice the depth, ~2.5x the parameters (our 256x10 = 21.5M). Owner asked for *wider*:
# 384x10 (36.2M params, 1.7x). Pipeline:
#   1. slhi2_384  -- supervised prior on the same 5.70M high-Elo positions, same settings as slhi2_256
#                    (2 epochs, batch 256, lr 1e-3, value weight 0.01). slhi2_256 took 77 min.
#   2. WIDE384    -- 600 guarded updates from slhi2_384 with the current best recipe: bn_refresh false,
#                    rehearsal 0.5, flat lr 1e-4, pfsp over 12 snapshots, guards; 400-game ladder + audit.
#   3. CONTROL600 -- LONG_NOBN + 600 with the pool unchanged (uniform, size 4): the missing control for
#                    the REFEREE / PFSP_NOBN arms (2 h).
# Claude's predictions (owner skipped): slhi2_384 held-out top-1 0.471 -> 0.48-0.49, ladder ~1000 (prior
# 256: 965); WIDE384 at 600 beats REHEARSE_NOBN_F's 1128 (same budget from the 256 prior) by 30-80 and
# lands near PFSP_NOBN's 1217; CONTROL600 lands 1180-1230, i.e. indistinguishable from PFSP_NOBN.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR256=experiments/human-pretraining/slhi2_256
PRIOR=experiments/human-pretraining/slhi2_384; mkdir -p $PRIOR
echo "=== SLHI2_384 start $(date +%H:%M:%S)"
$PY -m scripts.pretrain_human --out $PRIOR --num-filters 384 --num-blocks 10 --epochs 2 --eval-every 500 --eval-limit 2048 --train data/games/human_hi2_train.npz --eval data/games/human_hi2_eval.npz 2>&1 | grep -E "final|saved|Traceback|Error|device" | cut -c1-300
$PY -m scripts.eval_checkpoint_puzzles $PRIOR --out $PRIOR/puzzles_m1.json 2>&1 | tail -1
$PY -m scripts.eval_checkpoint_puzzles $PRIOR --eval data/puzzles/mate_in_2_eval.csv --out $PRIOR/puzzles_m2.json 2>&1 | tail -1
$PY -m scripts.eval_games $PRIOR --games 40 --seed 0 --out $PRIOR/games.json 2>&1 | grep -E "mate_in_one_rate|decisive"
echo "=== SLHI2_384 done $(date +%H:%M:%S)"

RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=600"
typeset -A INIT OPP EXTRA
INIT[WIDE384]=$PRIOR;                             OPP[WIDE384]=$PRIOR;    EXTRA[WIDE384]="opponent_pool_sampling=pfsp opponent_pool_size=12"
INIT[CONTROL600]=experiments/rehearsal/LONG_NOBN; OPP[CONTROL600]=$PRIOR256; EXTRA[CONTROL600]=""
for ARM in WIDE384 CONTROL600; do
  OUT=experiments/width/$ARM; mkdir -p $OUT
  echo "=== $ARM start $(date +%H:%M:%S) (init ${INIT[$ARM]}; ${EXTRA[$ARM]})"
  $PY -m scripts.run_experiment --out $OUT --set init_from=${INIT[$ARM]} opponent_prior=${OPP[$ARM]} ${=RECIPE} ${=EXTRA[$ARM]} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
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
done
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $PRIOR --elos 1320 1400 --games 100 --movetime 0.02 --out $PRIOR/elo_long.json 2>&1 | grep -E "^Elo|UCI"
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR256 SLHI2_384=$PRIOR PFSP_NOBN=experiments/opponent/PFSP_NOBN WIDE384=experiments/width/WIDE384 CONTROL600=experiments/width/CONTROL600 --games 100 --seed 23 --workers 1 --out experiments/win-matrix/matrix_wide384.json 2>&1 | grep -v OMP
echo "=== NIGHT384 all done $(date +%H:%M:%S)"
