## ADDED Requirements

### Requirement: Shard-wise training over several files
`scripts/pretrain_human.py` SHALL accept several `--train` files. Each epoch SHALL visit the files in a random order
drawn from the run's seed, load one file at a time, and visit every row of that file once in a random order. Every row
of every file SHALL be used exactly once per epoch.

#### Scenario: Every row once
- **WHEN** two training files of 5 and 3 rows are trained for 1 epoch with batch 2
- **THEN** 8 rows are visited, each once, in 3 + 2 = 5 batches (a shard's last partial batch is kept)

### Requirement: Cosine learning-rate schedule
With `--lr-schedule cosine`, the learning rate at optimizer step s of S total steps SHALL be
min_lr + (lr − min_lr) × (1 + cos(π × s / S)) / 2. The default `--lr-schedule constant` SHALL keep `--lr` throughout.

#### Scenario: Schedule values
- **WHEN** lr = 1e-3, min_lr = 1e-5 and S = 100
- **THEN** the rate is 1e-3 at step 0, 5.05e-4 at step 50 and 1e-5 at step 100
