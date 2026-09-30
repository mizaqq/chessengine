#!/bin/zsh
# Sparring boards (change sparring-boards, 2026-09-29; owner: "lets first try the spar to see if it increases
# at all, if it does then we run plain to verify if this is thanks to spar").
# The value-drop probe showed that against the lenient pool a gift gets the same advantage as a safe move
# (effect +0.01, 67% of gifts rewarded), while against Stockfish 1320 it is charged (−0.14). SPAR turns 3 of
# the 5 pool boards into boards against Stockfish UCI_Elo 1320 (20 ms/move, as on the ladder).
#   ./run_spar.sh SPAR    DATA4_256 + 600, pool 2 (uniform, size 4) + sparring 3
#   ./run_spar.sh PLAIN   DATA4_256 + 600, pool 5 (uniform, size 4), no sparring — only if SPAR increases
# Evaluations per arm: gift probe vs Stockfish 1320 and vs the prior (100 games per colour each), 200 games
# head to head vs DATA4_256 (and SPAR vs PLAIN for PLAIN), 400-game ladder, gift audit.
# Baseline: experiments/sparring/baseline_DATA4_{stockfish,prior}.json (same probe on DATA4_256).
# Owner's prediction: declined ("that's why I run the experiment").
# Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run_spar.sh SPAR|PLAIN}
START=experiments/human-pretraining/DATA4_256
PRIOR=experiments/human-pretraining/slhi4_256
OUT=experiments/sparring/$ARM; mkdir -p $OUT
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=uniform opponent_pool_size=4"
if [[ $ARM == SPAR ]]; then LAYOUT="opponent_pool_boards=2 sparring_boards=3 sparring_elo=1320 sparring_movetime=0.02"
elif [[ $ARM == PLAIN ]]; then LAYOUT="opponent_pool_boards=5 sparring_boards=0"
else echo "unknown arm $ARM"; exit 1; fi

echo "=== $ARM train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "human_top1", round(x.get("human_top1") or 0, 3), "prior_score", round(x["prior_score"], 2),
              "pool", round(x.get("pool_score") or 0, 2), "spar", x.get("sparring_score"), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2),
              "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"

$PY -m scripts.probe_gift_moves --ckpt $OUT --compare $PRIOR --games 100 --out experiments/sparring/gifts_${ARM}_stockfish.json 2>&1 | grep -v -E "OMP|^game pair"
$PY -m scripts.probe_gift_moves --ckpt $OUT --compare $PRIOR --games 100 --opponent prior --seed 1 --out experiments/sparring/gifts_${ARM}_prior.json 2>&1 | grep -v -E "OMP|^game pair"
MATCH="DATA4_256=$START $ARM=$OUT"
[[ $ARM == PLAIN && -d experiments/sparring/SPAR ]] && MATCH="$MATCH SPAR=experiments/sparring/SPAR"
$PY -m scripts.eval_matrix ${=MATCH} --games 100 --seed 29 --workers 1 --out experiments/sparring/matrix_${ARM}.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM all done $(date +%H:%M:%S)"
