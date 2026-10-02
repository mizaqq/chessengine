#!/bin/zsh
# After all three arms: 400 games per pairing over R05, R02, R0 and L95 (the start).
set -e
cd "$(dirname "$0")/../.."
D=experiments/anchoring
.venv/bin/python -m scripts.eval_matrix L95=experiments/baseline-spar/L95 R05=$D/R05 R02=$D/R02 R0=$D/R0 --games 200 --seed 43 --workers 1 --out $D/matrix.json 2>&1 | grep -v OMP
