#!/bin/zsh
# IQL on the human games (change iql-pretraining, 2026-10-07; owner: "Lets go with B", "yes", "yes";
# Kostrikov et al. 2021). Critics on whole July-2026 games (>= 2000 Elo), policies on the same data as BC1/AWR1:
#   C7 / C9      critic from VFIT, tau 0.7 / 0.9, 1 epoch, lr 3e-4, gamma 0.99, Polyak 0.005
#   IQL7 / IQL9  VFIT + 1 epoch policy extraction, weight min(exp(3 (Q - V)), 100) normalised to mean 1,
#                lr 1e-4, seed 0 (as BC1 1225 and AWR1 1248)
# Then: critic diagnostics (V explained variance; Q - V of gift vs safe human moves), ladders, 400 games per pairing
# between BC1, AWR1, IQL7 and IQL9. "IQL helps": an IQL arm >= 0.54 vs AWR1, or a ladder above AWR1's with
# non-overlapping CIs. Owner's prediction: not asked (optional).
# Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/offline-rl
DATA="--train data/games/human_hi4_train.npz --eval data/games/human_hi4_eval.npz --eval-every 1000 --eval-limit 4096"
for T in 7 9; do
  echo "=== C$T start $(date +%H:%M:%S)"
  mkdir -p $D/C$T
  $PY -m scripts.iql_critic --init-from $D/VFIT --out $D/C$T --train data/games/human_whole_train.npz --tau 0.$T > $D/C$T/train.log 2>&1
  grep -E "usable|saved|Traceback|Error" $D/C$T/train.log | cut -c1-300; tail -1 $D/C$T/critic_log.json 2>/dev/null
  grep '"step"' $D/C$T/train.log | tail -1 | cut -c1-300
  $PY -m scripts.iql_diagnose --critic $D/C$T --out $D/diag_C$T.json 2>&1 | grep -v OMP | tr -d '\n'; echo
  echo "=== IQL$T start $(date +%H:%M:%S)"
  mkdir -p $D/IQL$T
  $PY -m scripts.pretrain_human --out $D/IQL$T ${=DATA} --batch 256 --lr 1e-4 --seed 0 --init-from $D/VFIT --epochs 1 \
      --iql-critic $D/C$T --iql-beta 3 --iql-max-weight 100 > $D/IQL$T/train.log 2>&1
  grep -E "final|saved|Traceback|Error" $D/IQL$T/train.log | cut -c1-400
  grep '"step"' $D/IQL$T/train.log | tail -1 | grep -o '"awr_[a-z_]*": [0-9.]*' | tr '\n' ' '; echo
  echo "=== IQL$T done $(date +%H:%M:%S)"
done
for a in IQL7 IQL9; do
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $D/$a --elos 1320 1400 --games 100 --movetime 0.02 --out $D/$a/elo.json 2>&1 | grep -E "^Elo|UCI" | sed "s/^/$a /"
done
$PY -m scripts.eval_matrix BC1=$D/BC1 AWR1=$D/AWR1 IQL7=$D/IQL7 IQL9=$D/IQL9 --games 200 --seed 71 --workers 1 --out $D/matrix_iql.json 2>&1 | grep -v OMP
echo "=== all done $(date +%H:%M:%S)"
