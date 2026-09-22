## Context
`update_model` forms the PPO loss per minibatch; `resolve_eval_fn` composes the periodic
evaluation (puzzles, finishes, prior match). The prior's training data is bit-packed in
`data/games/*.npz` (obs 160 bytes, mask 585 bytes per row; `scripts/prepare_games.py`
`unpack_obs` / `unpack_mask`), the eval split in `human_hi2_eval.npz` (300k rows).

## Goals / Non-Goals
Goals: protect the human-move knowledge during PPO; make forgetting visible per evaluation.
Non-goals: changing the RL objective otherwise; search; engine labels (owner constraint).

## Decisions
- **Rehearsal set = a 400k-row random subset of the training split** (`scripts/subset_npz.py`;
  the full 5.7M rows unpack to ~4 GB and would sit next to the GPU run). 600 updates x 16 steps x
  256 = 2.5M draws, so each row is seen ~6 times; the eval split is never used for rehearsal.
- **Loss: masked cross-entropy to the human move**, the SL loss (`scripts/pretrain_human.py`
  `loss_terms` minus the value term). Per minibatch step, so it enters the same Adam step as the
  PPO terms; PPO-ptx does the same ("mixing the pretraining gradients into the PPO gradients").
- **`rehearsal_coef` 0.5 for the first arm.** Extremes: 0 = today's recipe; very large = the
  update is supervised learning with a PPO perturbation (head-to-head vs prior ~0.5, no gain).
  At coef 0.5 with CE ~1.9 (the prior's held-out CE) the term is ~0.95 vs a PPO policy term of
  ~0.01-0.05 — but the CE *gradient* is what matters and at the prior's optimum it is small on
  average and large exactly where the policy has drifted, which is the pull we want. InstructGPT
  needed 27.8 against a reward-scale objective; the dial `mean_rehearsal_ce` (should stay near
  1.9) and `human_top1` decide whether 0.5 is enough.
- **Human eval on a fixed 6000-row subset** of the eval split (seeded), reporting top-1 and exact
  KL to the frozen prior; cost ~10 s per evaluation on MPS.
- **Batch on the learner's device**: the sampler unpacks rows on CPU and moves the tensors.

## Risks / Trade-offs
- Rehearsal caps RL at "what does not contradict human play"; that is the point, and the ZD-50
  result (0.64 vs prior with only 5 points of top-1 lost) says there is room under that cap.
- 400k rows x (160 + 585) bytes packed = 300 MB resident; acceptable.
