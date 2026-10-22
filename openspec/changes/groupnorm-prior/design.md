## Context

- `ChessPolicyProbs` has BatchNorm in every residual block (two each), in the policy head (32 channels), in the value
  head (1 channel) and in the optional reply head (32 channels). `conv_input` has none.
- RL keeps the network in eval mode, so frozen BatchNorm statistics are used and `refresh_norm_stats` is optional. With
  GroupNorm, train and eval mode are identical, and `refresh_norm_stats` becomes a harmless no-op.
- The pretraining data is stored as `.npz` with packed observations and legal masks: about 0.76 GB per million rows,
  mostly the mask. 44M rows would be about 33 GB, and `merge_npz` would briefly need about twice that, on a 64 GB
  machine.
- The 2026-05 to 2026-08 months were streamed before with a 3M-position cap (`--stream --min-elo 2000`).

## Goals / Non-Goals

**Goals:**
- the GroupNorm option with checkpoint detection;
- shard-wise pretraining with a cosine schedule;
- the GN44 prior, its held-out and ladder evaluation, and GN128 after RL.

**Non-Goals:**
- a bigger network;
- retraining old lineages;
- changing the RL recipe beyond what GroupNorm implies;
- rehearsal (it stays 0).

## Decisions

- **The norm helper is `_norm(channels)`,** returning `nn.GroupNorm(min(32, channels), channels)` or
  `nn.BatchNorm2d(channels)`. Module names stay the same (`bn1`, `bn2`, the heads' index 1). The checkpoint keys
  therefore differ only by the absence of `running_mean`, `running_var` and `num_batches_tracked`, and that absence is
  how the norm is detected: `res_tower.0.bn1.running_mean` missing means `norm="group"`.
- **Group count:** 32 groups is Wu & He's default. For the 1-channel value head this degenerates to normalising the
  single channel over the 64 squares, which is the same as LayerNorm there.
- **Shards:** each prepared month is its own file. The epoch loop is: a random shard order, then for each shard, load it,
  permute its rows, step through them in batches, and free it. Memory is about one shard (~8.5 GB at 11M rows) plus the
  model. The month order changes every epoch.
- **Cosine schedule:** the step count S = Σ over shards of ceil(rows / batch) × epochs, known before training from the
  files' row counts. The rate is set before every optimizer step.
- **Evaluation set:** 2026-09 is prepared with the same filter into `human_hi09_*`. Its eval split (500k) is the
  held-out set for every comparison in this change. September's training split is not used.
- **Ladders at three seeds** for GN44, BC1 (it has seed 0 only, so seeds 1 and 2 are added), GN128 and B128 (which
  already has seeds 0, 1 and 2).
- **GN128** uses B128's recipe exactly, but `init_from` is GN44 and `opponent_prior` is GN44, so the pool and prior
  opponents are the new prior. Its human_top1 dial stays on `human_hi2_eval`. That set is contaminated for GN44 (the same
  months), so it is only read as a trend within the run.

## Risks / Trade-offs

- **GroupNorm is slightly slower** than BatchNorm in eval mode on MPS. To be measured on a smoke run.
- **Pretraining time:** about 44M rows × 2 epochs at roughly 2.6 h per 11.4M × 2 gives about 10 h. Streaming four months
  at 11M takes about 4-6 h. The total, before RL, is about 16 h.
- **Several changes at once** (data, norm and schedule): the gain cannot be split between them. That was accepted when
  the owner chose to keep 256×10.
- **If a month has fewer than 11M qualifying positions,** the cap is simply not reached. The streaming step reports the
  real count.
