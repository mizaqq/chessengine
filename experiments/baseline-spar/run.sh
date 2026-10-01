#!/bin/zsh
# Baseline and sparring at scale (2026-10-01; owner: "ok, following your recommendations").
# After three nulls (sparring 3 boards, learned exploiter, PPG/HL-Gauss), three arms from PLAIN2 (1318):
#   ./run.sh PLAIN4  PLAIN2 + 600 plain — is plain training still adding Elo? (+600 gave +45 last time)
#                    It is also the control for the two arms below.
#   ./run.sh SPAR4   PLAIN2 + 600, pool 3 + sparring 4 (Stockfish UCI_Elo 1320, 20 ms; PLAIN2 scores 0.43
#                    there). Stockfish was the only opponent that charged gifts (−0.14); with 3 boards in
#                    SPAR that charge was too small a share of the batch to move strength.
#   ./run.sh L95     PLAIN2 + 600 plain with gae_lambda 0.95: lower-variance advantage targets, some bias.
#   ./run.sh SPL95   PLAIN2 + 600, SPAR4 layout + gae_lambda 0.95 (2026-10-01, owner: "ok go with 1 then 2"):
#                    L95's advantages charged gifts vs Stockfish (−0.27 vs −0.03 at lambda 1); does Stockfish's
#                    punishment now reach the policy? Judged vs PLAIN4 and L95 (h2h, gift rate, ladder).
# Evaluations per arm: gift probe vs Stockfish 1320 and vs the prior, 200 games head to head vs PLAIN2
# (and vs PLAIN4 for SPAR4 and L95), gift audit, 400-game ladder.
# Owner's prediction: not asked (optional). Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run.sh PLAIN4|SPAR4|L95|SPL95}
START=experiments/exploiter/PLAIN2
PRIOR=experiments/human-pretraining/slhi4_256
D=experiments/baseline-spar
OUT=$D/$ARM; mkdir -p $OUT
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_file=data/games/human_hi2_rehearse.npz rehearsal_batch=256 rehearsal_coef=0.5 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=uniform opponent_pool_size=4"
if [[ $ARM == PLAIN4 ]]; then X="opponent_pool_boards=5"
elif [[ $ARM == SPAR4 ]]; then X="opponent_pool_boards=3 sparring_boards=4 sparring_elo=1320 sparring_movetime=0.02"
elif [[ $ARM == L95 ]]; then X="opponent_pool_boards=5 gae_lambda=0.95"
elif [[ $ARM == SPL95 ]]; then X="opponent_pool_boards=3 sparring_boards=4 sparring_elo=1320 sparring_movetime=0.02 gae_lambda=0.95"
else echo "unknown arm $ARM"; exit 1; fi

echo "=== $ARM train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=X} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "EV", x.get("mean_value_explained_variance"), "human_top1", round(x.get("human_top1") or 0, 3),
              "prior_score", round(x["prior_score"], 2), "pool", round(x.get("pool_score") or 0, 2), "spar", x.get("sparring_score"),
              "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "kl", round(x.get("mean_approx_kl") or 0, 3), "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"

$PY -m scripts.probe_gift_moves --ckpt $OUT --compare $PRIOR --games 100 --out $D/gifts_${ARM}_stockfish.json 2>&1 | grep -v -E "OMP|^game pair"
$PY -m scripts.probe_gift_moves --ckpt $OUT --compare $PRIOR --games 100 --opponent prior --seed 2 --out $D/gifts_${ARM}_prior.json 2>&1 | grep -v -E "OMP|^game pair"
MATCH="PLAIN2=$START $ARM=$OUT"
[[ $ARM != PLAIN4 && -d $D/PLAIN4 ]] && MATCH="$MATCH PLAIN4=$D/PLAIN4"
[[ $ARM == SPL95 ]] && MATCH="$MATCH L95=$D/L95"
$PY -m scripts.eval_matrix ${=MATCH} --games 100 --seed 37 --workers 1 --out $D/matrix_${ARM}.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine $ARM=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_$ARM.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
echo "=== $ARM all done $(date +%H:%M:%S)"
