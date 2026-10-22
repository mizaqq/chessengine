#!/bin/zsh
# Data for the GroupNorm prior (change groupnorm-prior, 2026-10-22; owner: "i agree, keep 256x10").
# Streams 2026-05..08 again with both players >= 2000, 8 positions per game, cap raised 3M -> 11M positions per month
# (prefix human_gn<MM>), then 2026-09 as the held-out month: 560k positions with 90% of games in the eval split
# (~500k eval positions, human_gn09_eval.npz; its small train split is not used).
# Launch outside the sandbox (download). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for M in 2026-05 2026-06 2026-07 2026-08; do
  P=human_gn${M#2026-}
  echo "=== prepare $M start $(date +%H:%M:%S)"
  $PY -m scripts.prepare_games --stream --month $M --min-elo 2000 --positions 11000000 --prefix $P --midgame-out midgame_starts_gn${M#2026-}.csv 2>&1 | grep -v OMP | grep -E "scanned|wrote|Traceback|Error" | tail -4
done
echo "=== prepare 2026-09 (held out) start $(date +%H:%M:%S)"
$PY -m scripts.prepare_games --stream --month 2026-09 --min-elo 2000 --positions 560000 --eval-frac 0.9 --prefix human_gn09 --midgame-out midgame_starts_gn09.csv 2>&1 | grep -v OMP | grep -E "scanned|wrote|Traceback|Error" | tail -4
echo "=== DATA done $(date +%H:%M:%S)"
