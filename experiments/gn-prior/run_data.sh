#!/bin/zsh
# Data for the GroupNorm prior (change groupnorm-prior, 2026-10-22; owner: "i agree, keep 256x10").
# Streams 2026-05..08 again with both players >= 2000, 8 positions per game, cap raised 3M -> 11M positions per month
# (prefix human_gn<MM>), then 2026-09 as the held-out month: 560k positions with 90% of games in the eval split
# (~500k eval positions, human_gn09_eval.npz; its small train split is not used).
# 2026-10-22: the first run streamed 2026-05 and then got 0 games for every later month (a transient server/network
# failure that curl -s hid). Now: a month whose files already hold rows is skipped; a failed month is retried 3 times,
# 10 min apart; prepare_games exits non-zero on an empty stream.
# Launch outside the sandbox (download). Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
rows() { $PY -c "import numpy as np,sys; print(int(np.load(sys.argv[1])['action'].shape[0]))" $1 2>/dev/null || echo 0; }
month() {   # month, positions, prefix, extra args
  local M=$1 N=$2 P=$3; shift 3
  if [[ $(rows data/games/${P}_eval.npz) -gt 0 ]]; then echo "=== $M already prepared ($P), skipping"; return 0; fi
  for TRY in 1 2 3; do
    echo "=== prepare $M try $TRY start $(date +%H:%M:%S)"
    if $PY -m scripts.prepare_games --stream --month $M --min-elo 2000 --positions $N --prefix $P "$@" 2>&1 | grep -v OMP | grep -E "scanned|wrote|Traceback|Error|yielded" | tail -4; then
      [[ $(rows data/games/${P}_eval.npz) -gt 0 ]] && return 0
    fi
    echo "=== $M failed, waiting 10 min"; sleep 600
  done
  echo "=== $M FAILED after 3 tries"; return 1
}
for M in 2026-05 2026-06 2026-07 2026-08; do
  month $M 11000000 human_gn${M#2026-} --midgame-out midgame_starts_gn${M#2026-}.csv
done
month 2026-09 560000 human_gn09 --eval-frac 0.9 --midgame-out midgame_starts_gn09.csv
echo "=== DATA done $(date +%H:%M:%S)"
