#!/bin/zsh
# Value learning (change value-learning, 2026-09-30; owner: "hl-gauss/ppg", "following recommendations", "1").
#   ./run_value.sh PPG     PLAIN2 + 600, single-network PPG (detached value in the policy phase; aux phase every
#                          32 updates: 6 epochs x 16 minibatches, beta_clone 1; Cobbe et al. 2021 defaults)
#   ./run_value.sh HLG     PLAIN2 + 600, HL-Gauss value head (51 bins on [-2.2, 2.2], sigma 0.75 bins;
#                          Farebrother et al. 2024), warm-started from the scalar head, 20 value-only updates
#   ./run_value.sh PLAIN3  PLAIN2 + 600 plain — only if PPG or HLG meets the increase rule (proposal)
# Evaluations per arm: gift probe vs Stockfish 1320 and vs the prior (with --dump -> calibration), 200 games
# head to head vs PLAIN2 (for PLAIN3: vs PPG and HLG too), gift audit, 400-game ladder.
# Claude's expectation: value metrics up, strength roughly flat, gifts unchanged. Owner: not asked.
# Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run_value.sh PPG|HLG|PLAIN3}
START=experiments/exploiter/PLAIN2
PRIOR=experiments/human-pretraining/slhi4_256
OUT=experiments/value/$ARM; mkdir -p $OUT
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=uniform opponent_pool_size=4 opponent_pool_boards=5"
if [[ $ARM == PPG ]]; then X="ppg=true ppg_interval=32 ppg_aux_epochs=6 ppg_aux_minibatches=16 ppg_beta_clone=1.0"
elif [[ $ARM == HLG ]]; then X="value_bins=51 value_min=-2.2 value_max=2.2 value_sigma_ratio=0.75 value_warmup_updates=20"
elif [[ $ARM == PLAIN3 ]]; then X=""
else echo "unknown arm $ARM"; exit 1; fi

echo "=== $ARM train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=X} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer|value head" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "EV", x.get("mean_value_explained_variance"), "vloss", x.get("mean_value_loss"), "human_top1", round(x.get("human_top1") or 0, 3),
              "prior_score", round(x["prior_score"], 2), "ppg_kl", x.get("ppg_policy_kl"), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2),
              "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"

$PY -m scripts.probe_gift_moves --ckpt $OUT --compare $PRIOR --games 100 --out experiments/value/gifts_${ARM}_stockfish.json 2>&1 | grep -v -E "OMP|^game pair"
$PY -m scripts.probe_gift_moves --ckpt $OUT --compare $PRIOR --games 100 --opponent prior --seed 2 --dump experiments/value/calibration_${ARM}_rows.json --out experiments/value/gifts_${ARM}_prior.json 2>&1 | grep -v -E "OMP|^game pair"
$PY -m scripts.value_calibration experiments/value/calibration_${ARM}_rows.json --out experiments/value/calibration_${ARM}.json 2>&1 | grep -v OMP
MATCH="PLAIN2=$START $ARM=$OUT"
if [[ $ARM == PLAIN3 ]]; then
  [[ -d experiments/value/PPG ]] && MATCH="$MATCH PPG=experiments/value/PPG"
  [[ -d experiments/value/HLG ]] && MATCH="$MATCH HLG=experiments/value/HLG"
fi
$PY -m scripts.eval_matrix ${=MATCH} --games 100 --seed 31 --workers 1 --out experiments/value/matrix_${ARM}.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM all done $(date +%H:%M:%S)"
