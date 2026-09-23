#!/bin/zsh
# Opponent-side arms, 2026-09-23 (owner: "on the opponent side i will follow your guidance").
# Step zero (scripts/blunder_audit_engine.py, 40 games vs Stockfish 1320): LONG_NOBN hangs >= 3 material
# on 7.3 of 100 plies (the 1320 engine: 4.1), every one of its 27 losses contains a punished gift, first
# one at network ply 17 (median). Both arms start from LONG_NOBN with the stable recipe (bn_refresh false,
# rehearsal 0.5, flat lr 1e-4, guards) and change only the opponents on the five pool boards:
#   REFEREE    -- pool_referee true: frozen opponents always cash in a rules mate / free piece >= 3
#                 (POOL_REF 2026-09-21 was a 120-update test on the 128 line during the BN-collapse era)
#   PFSP_NOBN  -- pfsp over all 12 snapshots of the run (AlphaStar f_hard, power 2, floor 0.05)
# Claude's predictions (owner skipped): REFEREE gifts/100 vs the engine 7.3 -> <= 5.5, ladder +30..80 over
# LONG_NOBN's 1170; PFSP_NOBN gifts unchanged within noise, ladder within +-30 of LONG_NOBN (the pool's
# members are all the same lineage, so prioritising among them adds little diversity).
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
START=experiments/rehearsal/LONG_NOBN
COMMON="init_from=$START opponent_prior=$PRIOR max_updates=600 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001"
typeset -A EXTRA
EXTRA[REFEREE]="pool_referee=true"
EXTRA[PFSP_NOBN]="opponent_pool_sampling=pfsp opponent_pool_size=12"
for ARM in REFEREE PFSP_NOBN; do
  OUT=experiments/opponent/$ARM; mkdir -p $OUT
  echo "=== $ARM start $(date +%H:%M:%S) (${EXTRA[$ARM]})"
  $PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA[$ARM]} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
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
$PY -m scripts.eval_matrix SLHI2_256=$PRIOR LONG_NOBN=$START REFEREE=experiments/opponent/REFEREE PFSP_NOBN=experiments/opponent/PFSP_NOBN --games 100 --seed 22 --workers 1 --out experiments/win-matrix/matrix_opponent.json 2>&1 | grep -v OMP
echo "=== OPPONENT all done $(date +%H:%M:%S)"
