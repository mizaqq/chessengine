#!/bin/zsh
# Drift probe (2026-09-22 evening). Every arm today drifted from the prior at the same rate
# (~0.3 nats at update 50, ~0.7 at 100) whatever the anchor, so the game reward's gradient is not
# what moves the policy. Candidates that act outside the anchored PPO step: self-imitation
# (4 unclipped optimizer steps per update toward the learner's own winning moves), the guided
# demos (25% teacher moves on curriculum boards). Three 100-update arms, recipe as LONG256X,
# read mean_prior_kl / prior_score at 50 and 100:
#   BASE100   -- unchanged recipe (drift reference; expected ~0.3 / ~0.7)
#   NOSIL100  -- sil_updates 0
#   NOGUIDE100 -- guide_epsilon 0
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PRIOR=experiments/human-pretraining/slhi2_256
COMMON="init_from=$PRIOR opponent_prior=$PRIOR max_updates=100 target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20"
for ARM in BASE100 NOSIL100 NOGUIDE100; do
  case $ARM in
    BASE100) EXTRA="guide_epsilon=0.25";;
    NOSIL100) EXTRA="guide_epsilon=0.25 sil_updates=0";;
    NOGUIDE100) EXTRA="guide_epsilon=0";;
  esac
  OUT=experiments/anchor/$ARM; mkdir -p $OUT
  echo "=== $ARM start $(date +%H:%M:%S) ($EXTRA)"
  $PY -m scripts.run_experiment --out $OUT --set ${=COMMON} ${=EXTRA} 2>&1 | grep -E "^device|done in|Traceback|Error|below" | cut -c1-200 || true
  $PY - <<PYEOF
import json
d = json.load(open("$OUT/run.json"))
for x in d["logs"]:
    if "prior_score" in x:
        print("$ARM", x["episode"], "prior_kl", round(x.get("mean_prior_kl") or 0, 3), "prior_score", round(x["prior_score"], 2), "entropy", round(x.get("mean_entropy_normalized_game") or 0, 2))
PYEOF
  echo "=== $ARM done $(date +%H:%M:%S)"
done
echo "=== DRIFT PROBE all done $(date +%H:%M:%S)"
