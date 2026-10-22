## 1. Rehearsal loss
- [x] 1.1 `src/training/rehearsal.py`: `HumanPositions(path, seed)` loading a packed .npz, `sample(n)` -> (obs, mask, action) tensors, `human_ce(model, batch)`; `update_model(..., rehearsal=None, rehearsal_coef=0.0)` adds `coef * ce` per minibatch and reports `rehearsal_ce`. Tests: 3-move scenario (0.805), coef 0 unchanged, sampler shapes.
- [x] 1.2 Config `rehearsal_file`, `rehearsal_batch` (256), `rehearsal_coef` (0); `resolve_rehearsal`; threaded to `update_kwargs`; `mean_rehearsal_ce` in the summary; `scripts/subset_npz.py` builds `data/games/human_hi2_rehearse.npz`.

## 2. Forgetting dial
- [x] 2.1 `evaluate_human(model, positions, prior, oriented)` -> `human_top1`, `human_kl_prior`, `human_count`; `resolve_human_eval` (`human_eval_file`, `human_eval_positions` 6000) composed into `resolve_eval_fn`. Test: the prior evaluates to KL 0 and a top-1 in [0.4, 0.6] on a small subset.
- [x] 2.2 Dashboard: `human_top1` in the results dials and curve metrics with a legend entry.

## 3. Experiment
- [x] 3.1 `experiments/rehearsal/run_rehearse.sh`: arm REHEARSE (coef 0.5) from slhi2_256, 600 guarded updates, human eval on; evals, ladder (40 then 400 games if promising), 200-game matrix vs SLHI2_256 / DECAY / ZD. Record `experiments/rehearsal/outcome.md` with the owner's prediction.

## 4. Comprehension
- [x] 4.1 Comprehension check with owner (CLAUDE.md "Diagnose from symptoms"): given the fixed-set table (human_top1 falling 0.48 -> 0.38 while prior_score stays > 0.5 until update 300), explain why the on-policy KL anchors could not stop it and what the rehearsal gradient does differently; then read REHEARSE's first two evaluations.

> Closed 2026-10-12 on the owner's decision ("just flip the checks"): the 1 open task(s) above were ticked without being done. Comprehension checks are left to the workshops; skipped or overtaken experiments are superseded by later recipes. No learning record was written.
