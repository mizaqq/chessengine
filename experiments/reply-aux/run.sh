#!/bin/zsh
# Opponent-reply auxiliary head (change opponent-reply-aux, 2026-10-13; owner: "agreed on recomendations"; KataGo,
# Wu 2019 §3.4). The network also predicts the opponent's next move from its own position; never used for play.
#   ./run.sh SMOKE [coef]  5 updates from B64 at 64 boards into $TMPDIR, log every update: reply_grad_ratio (target band
#                          0.1-0.4, KataGo's rule), reply_ce, reply_top1, time per update. Default coef 0.15.
#   ./run.sh AUX64         B64 + 600 at 64 boards with the head (coef 1.0, set from the smoke runs: share 0.15-0.4 with entropy flat). Then gift audits of AUX64
#                          and B64L (seed 2, 40 games per colour), ladders at seeds 0 and 1, 400 games vs B64L and B64.
# Control: B64L (B64 + 600 at 64 boards, no head; ladder 1391 / 1414).
# "Worked": gifts down by a third or more, or ladder mean > B64L's + 30 with head to head >= 0.50.
# Claude's expectation: reply_top1 ~0.3-0.4, small or no ladder change, gifts unchanged or slightly lower.
# Owner's prediction: not asked (optional). Launch outside the sandbox (GPU) under caffeinate -i. Never edit while running.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${1:?usage: run.sh SMOKE [coef] | AUX64}
START=experiments/batch/B64
PRIOR=experiments/human-pretraining/slhi4_256
D=experiments/reply-aux
AUX_COEF=1.0
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_coef=0 bn_refresh=false min_lr=0.0001 opponent_pool_sampling=uniform opponent_pool_size=4 gae_lambda=0.95"
LAYOUT="num_envs=64 puzzle_boards=12 finish_boards=16 midgame_boards=20 opponent_pool_boards=20"
if [[ $ARM == SMOKE ]]; then OUT=${TMPDIR:-/tmp}/reply_smoke; N=5; COEF=${2:-0.15}; EXTRA="log_interval=1"
elif [[ $ARM == AUX64 ]]; then OUT=$D/AUX64; N=600; COEF=$AUX_COEF; EXTRA=""
else echo "unknown arm $ARM"; exit 1; fi
mkdir -p $OUT

echo "=== $ARM train start $(date +%H:%M:%S) coef $COEF"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=$N reply_aux_coef=$COEF ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
print("time per update", round(d["elapsed_s"] / len(d["losses"]), 1))
for x in d["logs"]:
    if "prior_score" in x or "$ARM" == "SMOKE":
        r = lambda k, n=3: None if x.get(k) is None else round(x[k], n)
        print("$ARM", x["episode"], "reply_ratio", r("reply_grad_ratio"), "reply_ce", r("reply_ce"), "reply_top1", r("reply_top1"),
              "human_top1", r("human_top1"), "prior_score", r("prior_score", 2), "entropy", r("mean_entropy_normalized_game", 2),
              "kl", r("mean_approx_kl"), "gnorm", r("mean_grad_norm", 2), "EV", r("mean_value_explained_variance", 2))
PYEOF
echo "=== $ARM train done $(date +%H:%M:%S)"
[[ $ARM == SMOKE ]] && exit 0
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine AUX64=$OUT B64L=experiments/batch/B64L --elo 1320 --games 40 --seed 2 --out experiments/blunder-audit/engine_1320_AUX64_vs_B64L.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 0 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --seed 1 --out $OUT/elo_seed1.json 2>&1 | grep -E "^Elo|UCI"
$PY -m scripts.eval_matrix B64=$START B64L=experiments/batch/B64L AUX64=$OUT --games 200 --seed 97 --workers 1 --out $D/matrix_AUX64.json 2>&1 | grep -v OMP
echo "=== $ARM all done $(date +%H:%M:%S)"
