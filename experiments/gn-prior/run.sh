#!/bin/zsh
# GroupNorm prior and RL (change groupnorm-prior, 2026-10-22; owner: "i agree, keep 256x10"). Data: run_data.sh.
#   ./run.sh PRIOR  GN44: 256x10 GroupNorm, 2 epochs over human_gn05..08 (shard by shard), cosine lr 1e-3 -> 1e-5,
#                   batch 256, value weight 0.01. Then top-1 / CE on the held-out September set (human_gn09_eval) for
#                   GN44, slhi4_256 and BC1; ladders at seeds 0, 1, 2 for GN44 and seeds 1, 2 for BC1 (seed 0 exists).
#                   "Worked": GN44's ladder mean > BC1's + 30.
#   ./run.sh SMOKE  5 RL updates from GN44 at 128 boards (B128's recipe): first-update KL and time per update.
#   ./run.sh RL     GN128 = GN44 + 600 with B128's recipe; ladders at seeds 0, 1, 2; 400 games vs B128.
#                   "Worked": GN128's ladder mean > B128's (~1476) + 30.
# Claude's expectation: GN44 Sep top-1 ~0.52-0.53, ladder ~1300; GN128 50-100 above B128. Owner's prediction: optional.
# Launch outside the sandbox (GPU) under caffeinate -i. Never edit this file while it runs.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/gn-prior
G=data/games
PRIOR=$D/GN44
ARM=${1:?usage: run.sh PRIOR | SMOKE | RL}
RECIPE="target_kl=0.02 stop_below_prior=0.5 stop_patience=2 prior_eval_games=40 guide_epsilon=0.25 technique_curriculum=levels finish_source=mixed finish_depth_start=20 finish_depth_max=20 human_eval_positions=6000 rehearsal_coef=0 bn_refresh=false min_lr=0.0001 opponent_pool_sampling=uniform opponent_pool_size=4 gae_lambda=0.95"
LAYOUT="num_envs=128 puzzle_boards=24 finish_boards=32 midgame_boards=40 opponent_pool_boards=40"
ladders() { for S in $2; do OMP_NUM_THREADS=4 $PY -m scripts.eval_elo $1 --elos 1320 1400 --games 100 --movetime 0.02 --seed $S --out $1/elo_seed$S.json 2>&1 | grep -E "^Elo"; done; }
if [[ $ARM == PRIOR ]]; then
  mkdir -p $PRIOR
  echo "=== GN44 pretrain start $(date +%H:%M:%S)"
  $PY -m scripts.pretrain_human --out $PRIOR --num-filters 256 --num-blocks 10 --norm group --epochs 2 --batch 256 \
      --lr 1e-3 --lr-schedule cosine --min-lr 1e-5 --eval-every 2000 --eval-limit 4096 \
      --train $G/human_gn05_train.npz $G/human_gn06_train.npz $G/human_gn07_train.npz $G/human_gn08_train.npz \
      --eval $G/human_gn09_eval.npz 2>&1 | grep -E "^train|final|saved|Traceback|Error|device" | cut -c1-300
  echo "=== GN44 pretrain done $(date +%H:%M:%S)"
  $PY - <<PYEOF
import json
from scripts.pretrain_human import load, evaluate
from src.model.checkpoints import load_models
from src.model.device import resolve_device
ev = load("$G/human_gn09_eval.npz"); dev = resolve_device("auto"); out = {}
for name, d in (("GN44", "$PRIOR"), ("slhi4_256", "experiments/human-pretraining/slhi4_256"), ("BC1", "experiments/offline-rl/BC1")):
    m = load_models(d)[0].to(dev).eval()
    out[name] = evaluate(m, ev)
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[name].items()}, flush=True)
json.dump(out, open("$D/heldout_sep.json", "w"), indent=1)
PYEOF
  ladders $PRIOR "0 1 2"
  ladders experiments/offline-rl/BC1 "1 2"
  echo "=== PRIOR all done $(date +%H:%M:%S)"
elif [[ $ARM == SMOKE ]]; then
  OUT=${TMPDIR:-/tmp}/gn_smoke; rm -rf $OUT; mkdir -p $OUT
  $PY -m scripts.run_experiment --out $OUT --set init_from=$PRIOR opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=5 log_interval=1 2>&1 | grep -E "^device|done in|Traceback|Error" | cut -c1-120 || true
  $PY -c "import json; d=json.load(open('$OUT/run.json')); print('time per update', round(d['elapsed_s']/len(d['losses']),1)); [print(x['episode'], 'kl', round(x['mean_approx_kl'],4), 'clip', round(x['mean_clip_fraction'],3), 'entropy', round(x['mean_entropy_normalized_game'],3), 'gnorm', round(x['mean_grad_norm'],2)) for x in d['logs']]"
elif [[ $ARM == RL ]]; then
  OUT=$D/GN128; mkdir -p $OUT
  echo "=== GN128 train start $(date +%H:%M:%S)"
  $PY -m scripts.run_experiment --out $OUT --set init_from=$PRIOR opponent_prior=$PRIOR ${=RECIPE} ${=LAYOUT} max_updates=600 2>&1 | grep -E "^device|done in|Traceback|Error|below|optimizer" | cut -c1-300 || true
  $PY -c "import json; d=json.load(open('$OUT/run.json')); print('time per update', round(d['elapsed_s']/len(d['losses']),1)); [print('GN128', x['episode'], 'entropy', round(x.get('mean_entropy_normalized_game') or 0,3), 'kl', round(x.get('mean_approx_kl') or 0,4), 'gnorm', round(x.get('mean_grad_norm') or 0,2), 'prior_score', round(x.get('prior_score') or 0,2), 'human_top1', round(x.get('human_top1') or 0,3)) for x in d['logs'] if x['episode'] % 50 == 0]"
  echo "=== GN128 train done $(date +%H:%M:%S)"
  ladders $OUT "0 1 2"
  $PY -m scripts.eval_matrix B128=experiments/batch/B128 GN128=$OUT --games 200 --seed 127 --workers 1 --out $D/matrix_GN128.json 2>&1 | grep -v OMP
  echo "=== RL all done $(date +%H:%M:%S)"
else echo "unknown arm $ARM"; exit 1; fi
