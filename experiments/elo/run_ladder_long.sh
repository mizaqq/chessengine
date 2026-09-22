#!/bin/zsh
# Longer ladder (owner 2026-09-22: "go"): 100 games per colour at 1320 and 1400 only (400 games
# per checkpoint) for the prior and the two best RL arms, to resolve whether RL added strength.
# CPU only; runs alongside the GPU arms.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for E in SLHI2_256=experiments/human-pretraining/slhi2_256 DECAY=experiments/width/DECAY ZIEGLER=experiments/anchor/ZIEGLER; do
  NAME=${E%%=*}; DIR=${E#*=}
  echo "=== ELO-LONG $NAME start $(date +%H:%M:%S)"
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $DIR --elos 1320 1400 --games 100 --movetime 0.02 --out experiments/elo/long_$NAME.json 2>&1 | grep -v OMP
done
echo "=== ELO-LONG all done $(date +%H:%M:%S)"
