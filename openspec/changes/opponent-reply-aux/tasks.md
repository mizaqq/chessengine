## 1. Network

- [x] 1.1 `ChessPolicyProbs(reply_head=False)`: the zero-initialised `reply_head` on the policy head's features, and a
  forward option `return_reply_logits` that also returns the reply logits. Verify with tests:
  - a fresh head gives a uniform masked softmax;
  - the policy and value outputs are unchanged by the head;
  - B64's checkpoint loads with the head at zero and everything else equal;
  - a checkpoint with the head loads into a network without it.

## 2. Targets, loss and config

- [x] 2.1 Reply targets per rollout (`reply_action`, `reply_mask`, `reply_valid`), gathered via `_gather_side(extra=)`.
  Verify the spec's 3-step scenario and the game-end scenario with a test.
- [x] 2.2 The auxiliary CE in `update_model`, plus `reply_ce`, `reply_top1` and `reply_grad_ratio` (first minibatch,
  trunk parameters). Verify with tests: a fresh head with 20 legal moves at coef 0.15 adds 0.449; coef 0 leaves the
  update bit-identical.
- [x] 2.3 `reply_aux_coef` in `train.py` and `train_default.yaml` (default 0, commented), building the head when > 0.
  Verify with a config test and the full suite.

## 3. Experiment

- [x] 3.1 `experiments/reply-aux/run.sh` with `SMOKE` and `AUX64`. Run `SMOKE` (5 updates from B64 at 64 boards,
  coef 0.15) and record `reply_grad_ratio`, `reply_ce`, `reply_top1` and the time per update. If the ratio is outside
  0.1-0.4, set the coefficient by proportion and repeat once.
  Done 2026-10-13. 0.15 gave a share of about 0.02. Raising it narrowed the policy (entropy −28% at 0.5, −38% at
  1.5; a coef-0 control stayed flat). On the owner's choice, the head moved to its own trunk branch, which kept
  entropy flat, and got its own gradient clip, so it no longer halves PPO's step. Final: coef 1.0, share 0.15-0.4,
  entropy, KL and grad norm level with the control. 18.6 s per update.
- [ ] 3.2 Run `AUX64` under `caffeinate -i` with the sandbox off: training, the gift audits of AUX64 and B64L (seed 2,
  40 games per colour), ladders at seeds 0 and 1, and 400 games vs B64L and B64.
- [ ] 3.3 Write `experiments/reply-aux/outcome.md`: gifts, strength, the head's dials and health against B64L, and the
  verdict.

## 4. Comprehension check with owner

- [ ] 4.1 Comprehension check with owner (CLAUDE.md task type *Trace by hand*): a 4-ply rollout on one board, with the
  learner at plies 0 and 2, the opponent at plies 1 and 3, and the game ending at ply 3. Say which learner plies get a
  reply target and which action and mask each uses; then a fresh head's loss at coef 0.15 with 20 legal replies. Then
  *Explain back*: why predicting the reply from the opponent's own position would teach a both-colours network nothing.
  Record demonstrated understanding in `learning/records/`.
