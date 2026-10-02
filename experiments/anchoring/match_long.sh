#!/bin/zsh
# After R0L and R05L: 400 games per pairing over R0, R05, R0L, R05L.
set -e
cd "$(dirname "$0")/../.."
D=experiments/anchoring
.venv/bin/python -m scripts.eval_matrix R0=$D/R0 R05=$D/R05 R0L=$D/R0L R05L=$D/R05L --games 200 --seed 47 --workers 1 --out $D/matrix_long.json 2>&1 | grep -v OMP
