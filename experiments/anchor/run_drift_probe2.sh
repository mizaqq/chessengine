#!/bin/zsh
# Drift probe 2 (2026-09-22 evening). Probe 1: self-imitation off and guidance off left the drift
# unchanged (0.33-0.39 nats at 50, 0.49-0.55 at 100, baseline 0.36 / 0.49). Remaining candidates
# inside the PPO step: the value loss on the shared trunk (interference, Cobbe et al. 2021 PPG),
# the entropy bonus, and the raw step size (DECAY slowed the drift). Three 100-update arms:
#   VC01   -- value_coef 0.1 (default 1.0 in the ppo preset)
#   ENT0   -- entropy_coef 0
#   LR5    -- learning_rate 5e-5 (half; lr scaling of the drift)
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=100 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20"
for ARM in VC01 ENT0 LR5; do
  case $ARM in
    VC01) EXTRA="value_coef=0.1";;
    ENT0) EXTRA="entropy_coef=0";;
    LR5) EXTRA="learning_rate=0.00005 min_lr=0.00005";;
  esac
  OUT=experiments/anchor/$ARM; mkdir -p $OUT
  echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
  $PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-200 || true
  $PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "prior_kl", round(x.get("mean_prior_kl") or 0, 3), "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2), "approx_kl", round(x.get("mean_approx_kl") or 0, 3))
PYEOF
  echo "=== $ARM done $(date +%H:%M:%S)"
done
echo "=== DRIFT PROBE 2 all done $(date +%H:%M:%S)"
