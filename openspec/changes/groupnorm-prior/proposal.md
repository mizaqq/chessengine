## Why

Every RL-side setting is now tuned around B128 (~1476 over three ladder seeds). The batch, MMD and the learning rate all
turned out to be the same noise lever, and the new techniques added nothing on top. The one lever that has paid every
time is the human-data prior: 2.85M → 5.7M → 11.4M positions took the bare prior from 428 to 965 to 1140, and the curve
has not bent.

Two more things are known to be left on the table:
- the prior was trained at a constant lr of 1e-3, and one extra epoch at 1e-4 gave +85 (BC1);
- BatchNorm caused the September collapse, and it has been frozen ever since. The owner decided on 2026-09-25 that the
  next from-scratch network uses position-local normalisation.

The owner chose this as the next step (2026-10-22: "yes"), with about 4× the data, GroupNorm, cosine decay and 256×10
("i agree, keep 256x10").

## What Changes

- **Data:**
  - stream 2026-05, 06, 07 and 08 again, with both players ≥ 2000 and 8 positions per game as before, but with the cap
    raised from 3M to 11M positions per month, so many more games per month. About 44M training positions in total.
  - **2026-09 becomes a held-out evaluation month** (500k positions) that no network trains on.
  - The four training months overlap the games behind `human_hi4_eval`, so the new prior cannot be scored fairly on that
    set. Both the old prior and the new one are scored on the September set instead.
- **Network option `norm: group`:** every BatchNorm (residual blocks, policy, value and reply heads) becomes
  GroupNorm(32 groups, or fewer for narrow layers). The default stays `batch`, so every old checkpoint loads unchanged.
  The norm type is read off the checkpoint.
- **Pretraining (`scripts/pretrain_human.py`):**
  - several `--train` files, trained shard by shard: one month in memory at a time, in a random shard order each epoch,
    shuffled within the shard. This keeps memory at about 9 GB instead of about 33 GB plus a merge peak.
  - `--lr-schedule cosine`: cosine decay from `--lr` to `--min-lr` over all steps.
  - `--norm group`.
- **The prior GN44:** 256×10 with GroupNorm, 2 epochs over about 44M positions, lr 1e-3 → 1e-5 by cosine, batch 256.
- **Then RL (GN128):** GN44 + 600 updates with B128's recipe (128 boards, rehearsal 0, λ 0.95, flat lr 1e-4).
  `bn_refresh` is irrelevant without BatchNorm.

## Capabilities

### New Capabilities
- `human-pretraining`: shard-wise training over several files and a cosine learning-rate schedule. There is no main spec
  for pretraining yet; earlier pretraining changes are unarchived.

### Modified Capabilities
- `shared-policy-network`: an optional GroupNorm variant, recognised from the checkpoint.

## Alternatives considered

- **LayerNorm** (Ba et al. 2016, https://arxiv.org/abs/1607.06450). It also normalises per position, but over all
  channels and squares at once. GroupNorm (Wu & He 2018, https://arxiv.org/abs/1803.08494) was introduced as the
  batch-independent replacement for BatchNorm in convolutional networks, and it matches BatchNorm's accuracy there at
  small batches.
- **Keeping frozen BatchNorm.** It works, but it is the reason `bn_refresh`, the eval-mode rules and the September
  collapse exist. The owner already chose to drop it.
- **Step decay or one extra low-lr epoch (BC1)** instead of cosine. Cosine (Loshchilov & Hutter 2017,
  https://arxiv.org/abs/1608.03983) decays smoothly with no extra phase to tune.
- **256×20** (the owner's other option). Capacity was null at 5.7M (workshop 6). It might pay at 44M, but it would double
  pretraining time and mix two changes.

## How we will know it worked

- **Prior:**
  - September held-out top-1 and cross-entropy, GN44 against slhi4_256 (0.493 on hi4_eval) and BC1 (0.505);
  - the ladder at seeds 0, 1 and 2 against slhi4_256 (1140) and BC1 (1225).
  - "Worked" means a ladder mean above BC1's by more than 30.
- **After RL:** GN128's ladder at three seeds against B128 (~1476). "Worked" means more than 30 above.
- **Health:** without BatchNorm the train/eval distinction disappears. The PPO ratio at the first step must be exactly
  1, and KL per update stays near B128's.

Owner's prediction: _not asked (optional)._ Claude's expectation:
- GN44's September top-1 around 0.52-0.53;
- the prior's ladder about 1300 (4× data was worth +175 over the last two doublings combined, plus about +85 from the lr
  schedule);
- GN128 above B128 by 50-100.

## What to understand

- Why BatchNorm's statistics depend on the batch, and how GroupNorm removes that by normalising within one position.
- Why a decaying learning rate finishes higher: big steps explore, small steps settle (BC1's +85).
- Why the held-out set has to come from a month that no network trained on.
- **Outside chess:** pretraining on more logged human decisions before RL fine-tuning is the standard recipe for large
  models. Most of the gain comes from data and the optimisation schedule, not from the RL algorithm.

## Impact

- `src/model/chess_model.py`, `src/model/checkpoints.py`: the norm option and its detection from a checkpoint.
- `scripts/pretrain_human.py`: several training files, the shard loop, `--lr-schedule`, `--min-lr` and `--norm`.
- `scripts/prepare_games.py`: no change; `--positions` and `--stream` already exist.
- Tests in `tests/model/` and `tests/scripts/`. New driver `experiments/gn-prior/run.sh`.
