#!/bin/zsh
# Random Network Distillation (change rnd-exploration, 2026-10-09; owner: "lets try it out"; Burda et al. 2018).
# RND64 = R0 + 600 with B64's layout (64 boards: puzzle 12, finishing 16, mid-game 20, pool 20), rehearsal 0,
# gae_lambda 0.95, plus a novelty bonus rnd_coef 0.5 per learner move (~0.4 per game at the start, fading as positions become
# familiar; owner chose option A, "go with a", after 0.01 gave only 0.003-0.02 per game in the smoke run).
# Control: B64 (the same without the bonus, 1401). Evaluations: ladder, gift audit, 400 games vs B64 and R0.
# "RND helps": >= 0.54 vs B64, or a ladder above B64's with non-overlapping CIs.
# Claude's stated expectation: small or zero, possibly slightly negative. Owner's prediction: not asked (optional).
# Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/rnd
OUT=$D/RND64; mkdir -p $OUT
START=experiments/anchoring/R0
PRIOR=experiments/human-pretraining/slhi4_256
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_coef=0 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=uniform opponent_pool_size=4 gae_lambda=0.95"
LAYOUT="num_envs=64 puzzle_boards=12 finish_boards=16 midgame_boards=20 opponent_pool_boards=20"
X="rnd_coef=0.5 rnd_predictor_fraction=0.25 rnd_lr=0.0001"
echo "=== RND64 train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} ${=X} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x and x["episode"] % 100 == 0:
        print("RND64", x["episode"], "bonus", round(x.get("rnd_bonus_mean") or 0, 3), "per_game", round(x.get("rnd_reward_per_game") or 0, 3),
              "rnd_loss", round(x.get("rnd_loss") or 0, 5), "distinct", round(x.get("distinct_positions") or 0, 3),
              "human_top1", round(x.get("human_top1") or 0, 3), "prior_score", round(x["prior_score"], 2),
              "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "kl", round(x.get("mean_approx_kl") or 0, 3),
              "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
echo "=== RND64 train done $(date +%H:%M:%S)"
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine RND64=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_RND64.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
$PY -m scripts.eval_matrix RND64=$OUT B64=experiments/batch/B64 R0=$START --games 200 --seed 79 --workers 1 --out $D/matrix_RND64.json 2>&1 | grep -v OMP
echo "=== RND64 all done $(date +%H:%M:%S)"
