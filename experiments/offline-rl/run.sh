#!/bin/zsh
# Offline RL: advantage-weighted regression on the human games (change awr-pretraining, 2026-10-05; owner:
# "okay go on", "okay, go with vfit"; Peng et al. 2019). Every arm fine-tunes the same copy of slhi4_256:
#   VFIT   slhi4_256 + 0.25 epoch value-head-only (the policy is bit-identical to the prior)
#   BC1    VFIT + 1 epoch plain behaviour cloning (the control)
#   AWR1   VFIT + 1 epoch AWR, beta 1   (weights clipped at 20, normalised to mean 1 per batch)
#   AWR05  VFIT + 1 epoch AWR, beta 0.5
# lr 1e-4, batch 256, seed 0 (same data order) for every arm. Evaluations: 400-game ladder each, 400 games per
# pairing between slhi4_256, BC1, AWR1 and AWR05. "AWR helps": an AWR arm >= 0.54 vs BC1, or a ladder above BC1's
# with non-overlapping CIs. Owner's prediction: not asked (optional).
# Launch outside the sandbox (GPU). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/offline-rl
PRIOR=experiments/human-pretraining/slhi4_256
DATA="--train data/games/human_hi4_train.npz --eval data/games/human_hi4_eval.npz --eval-every 1000 --eval-limit 4096"
step() { echo "=== $1 start $(date +%H:%M:%S)"; mkdir -p $D/$1; $PY -m scripts.pretrain_human --out $D/$1 ${=DATA} --batch 256 --lr 1e-4 --seed 0 ${@:2} > $D/$1/train.log 2>&1; grep -E "final|saved|Traceback|Error" $D/$1/train.log | cut -c1-400; echo "=== $1 done $(date +%H:%M:%S)"; }

step VFIT --init-from $PRIOR --value-only --epochs 1 --max-batches 11130
step BC1 --init-from $D/VFIT --epochs 1
step AWR1 --init-from $D/VFIT --epochs 1 --awr-beta 1 --awr-max-weight 20
step AWR05 --init-from $D/VFIT --epochs 1 --awr-beta 0.5 --awr-max-weight 20
for a in BC1 AWR1 AWR05; do
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $D/$a --elos 1320 1400 --games 100 --movetime 0.02 --out $D/$a/elo.json 2>&1 | grep -E "^Elo|UCI" | sed "s/^/$a /"
done
$PY -m scripts.eval_matrix SL4=$PRIOR BC1=$D/BC1 AWR1=$D/AWR1 AWR05=$D/AWR05 --games 200 --seed 61 --workers 1 --out $D/matrix.json 2>&1 | grep -v OMP
echo "=== all done $(date +%H:%M:%S)"
