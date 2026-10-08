#!/bin/zsh
# Is the IQL critic under-trained? (2026-10-08, owner: "okay") C9X = C9's recipe (tau 0.9, VFIT start, lr 3e-4,
# gamma 0.99, Polyak 0.005) for 5 passes over the first 2.3M whole-game rows (~30k games): the same ~45k steps as C9
# but each transition seen 5 times. Diagnostic after every pass; no policy is trained (owner decides after).
# Under-training confirmed if gift - safe grows clearly past C9's -0.018 and V explained variance rises past 0.084.
# Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/offline-rl
mkdir -p $D/C9X
echo "=== C9X start $(date +%H:%M:%S)"
$PY -m scripts.iql_critic --init-from $D/VFIT --out $D/C9X --train data/games/human_whole_train.npz --tau 0.9 \
    --rows 2300000 --epochs 5 --epoch-checkpoints > $D/C9X/train.log 2>&1
grep -E "usable|saved|Traceback|Error" $D/C9X/train.log | cut -c1-200
for e in 1 2 3 4; do
  $PY -m scripts.iql_diagnose --critic $D/C9X/epoch_$e --out $D/diag_C9X_e$e.json 2>&1 | grep -v OMP | tr -d '\n ' | sed "s/^/epoch $e /"; echo
done
$PY -m scripts.iql_diagnose --critic $D/C9X --out $D/diag_C9X_e5.json 2>&1 | grep -v OMP | tr -d '\n ' | sed "s/^/epoch 5 /"; echo
echo "=== C9X all done $(date +%H:%M:%S)"
