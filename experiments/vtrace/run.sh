#!/bin/zsh
# V-trace replay (change vtrace-replay, 2026-10-08; owner: "go vtrace", "yes", "yes"; Espeholt et al. 2018,
# Hilton et al. 2021). VT4 = R0 + 600 at 16 boards, each update on the newest rollout plus the 3 before it
# (~4k plies), V-trace targets, decoupled PPO (clip around pi_start, weight min(1, pi_start/mu)), 4 epochs x 4
# minibatches = B64's 16 steps on 1k-ply minibatches. Compared with B64 (same batch, all fresh, 4x the games, 1401)
# and R0L (16 boards fresh, 1359): ladder + 400 games each vs B64, R0L, R0.
# "Replay works": VT4 >= 0.54 vs R0L, or >= 0.50 vs B64 in less wall-clock. Owner's prediction: not asked (optional).
# Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/vtrace
OUT=$D/VT4; mkdir -p $OUT
START=experiments/anchoring/R0
PRIOR=experiments/human-pretraining/slhi4_256
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_coef=0 bn_refresh=false min_lr=0.0001 max_updates=600 opponent_pool_sampling=uniform opponent_pool_size=4 opponent_pool_boards=5 gae_lambda=0.95"
X="replay_rollouts=4 vtrace_rho_bar=1.0 vtrace_c_bar=1.0 ppo_epochs=4 ppo_minibatches=4"
echo "=== VT4 train start $(date +%H:%M:%S)"
$PY -m scripts.run_experiment --out $OUT --set init_from=$START opponent_prior=$PRIOR ${=RECIPE} ${=X} 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
$PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x and x["episode"] % 100 == 0:
        print("VT4", x["episode"], "rho", round(x.get("replay_rho_mean") or 0, 3), "capped", round(x.get("replay_rho_clipped") or 0, 3),
              "stale", x.get("replay_stale_share"), "EV", round(x.get("mean_value_explained_variance") or 0, 2),
              "human_top1", round(x.get("human_top1") or 0, 3), "prior_score", round(x["prior_score"], 2),
              "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "kl", round(x.get("mean_approx_kl") or 0, 3),
              "gnorm", round(x.get("mean_grad_norm") or 0, 2))
PYEOF
echo "=== VT4 train done $(date +%H:%M:%S)"
OMP_NUM_THREADS=4 $PY -m scripts.blunder_audit_engine VT4=$OUT --elo 1320 --games 20 --seed 1 --out experiments/blunder-audit/engine_1320_VT4.json 2>&1 | grep -v OMP
OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $OUT --elos 1320 1400 --games 100 --movetime 0.02 --out $OUT/elo.json 2>&1 | grep -E "^Elo|UCI"
$PY -m scripts.eval_matrix VT4=$OUT B64=experiments/batch/B64 R0L=experiments/anchoring/R0L R0=$START --games 200 --seed 73 --workers 1 --out $D/matrix_VT4.json 2>&1 | grep -v OMP
echo "=== VT4 all done $(date +%H:%M:%S)"
