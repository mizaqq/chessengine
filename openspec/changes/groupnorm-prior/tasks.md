## 1. Network

- [x] 1.1 `ChessPolicyProbs(norm="batch"|"group")`, and `architecture_of` reading the norm from the checkpoint. Verify
  the three spec scenarios with tests (batch independence in both modes, old checkpoints unchanged, group counts), and
  that a GroupNorm network trains through `run_training_from_config` (integration smoke).

## 2. Pretraining

- [ ] 2.1 `pretrain_human.py`: several `--train` files trained shard-wise, `--lr-schedule constant|cosine`, `--min-lr`
  and `--norm`. Verify the spec scenarios with tests (every row once in 5 batches; the schedule values), and the full
  suite.

## 3. Data, prior and RL

- [ ] 3.1 `experiments/gn-prior/run.sh` with `DATA` (stream 2026-05..08 at 11M positions each, plus 2026-09 for
  evaluation), `PRIOR` (GN44: 2 epochs, cosine 1e-3 → 1e-5, then held-out top-1 and CE on the September eval for GN44,
  slhi4_256 and BC1, and ladders at seeds 0, 1 and 2 for GN44 plus seeds 1 and 2 for BC1), `SMOKE` (5 RL updates from
  GN44 at 128 boards: the first-step ratio and the time per update) and `RL` (GN128 + three ladder seeds + 400 games vs
  B128).
- [ ] 3.2 Run DATA, then PRIOR, with a check-in after PRIOR before RL.
- [ ] 3.3 Run SMOKE, then RL.
- [ ] 3.4 Write `experiments/gn-prior/outcome.md`: data counts, the prior's numbers against slhi4_256 and BC1, GN128
  against B128, and the verdict.

## 4. Comprehension check with owner

- [ ] 4.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*): the cosine rate at steps 0, 50 and 100
  of 100 (lr 1e-3, min 1e-5), and why a position's output under BatchNorm in train mode depends on the other positions
  in its batch while under GroupNorm it does not. Then *Explain back*: why the September month is held out. Record
  demonstrated understanding in `learning/records/`.
