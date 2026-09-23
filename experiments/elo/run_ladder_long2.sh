#!/bin/zsh
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for E in REHEARSE_NOBN_F=experiments/rehearsal/REHEARSE_NOBN_F NOBN_PLAIN=experiments/rehearsal/NOBN_PLAIN; do
  NAME=${E%%=*}; DIR=${E#*=}
  echo "=== ELO-LONG $NAME start $(date +%H:%M:%S)"
  OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $DIR --elos 1320 1400 --games 100 --movetime 0.02 --out experiments/elo/long_$NAME.json 2>&1 | grep -v OMP
done
echo "=== ELO-LONG2 all done $(date +%H:%M:%S)"
