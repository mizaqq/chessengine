## Context

- The shared network (`ChessPolicyProbs`) has a policy head:
  - a 1×1 conv to 32 channels, BatchNorm, ReLU and flatten, giving 2048 features;
  - then `Linear(2048, 4674)`.
- Observations are oriented to the mover. Move indices are relative to the mover (`src/model/orientation.py`). A reply
  index is therefore in the *opponent's* move frame. That is a fixed relabelling the head can learn, so it needs no
  conversion.
- A rollout is a list of `StepRecord`s, one per ply, across all boards. Each step has `player`, `action`, `legal_mask`,
  `done` and the `learner` mask. `_gather_side` collects one side's learner plies for the update. Its `extra=` argument
  (added for V-trace) gathers extra per-step tensors in the same order.
- The checkpoint load (`src/model/checkpoints.py`) keeps only keys with matching shapes, with `strict=False`. A new
  head therefore stays at its init when loaded from an old checkpoint.
- The recipe for the experiment is B64's: 64 boards, rehearsal 0, λ 0.95, flat lr 1e-4, frozen BN, replay off and RND
  off.

## Goals / Non-Goals

**Goals:**
- The reply head and loss exactly as in the specs, off by default.
- A measured gradient share, so the weight is set by KataGo's 10-40% rule.
- AUX64 against the existing control B64L, with a fairer gift audit (40 games per colour, both arms, a new seed).

**Non-Goals:**
- Reply targets in human-game pretraining. It is possible later with `prepare_games --whole-games`.
- Predicting further ahead than one reply, or conditioning on the learner's own move.
- Using the reply head for play or as an opponent model.

## Decisions

- **Head placement (revised 2026-10-13 after the smoke runs, owner's option 1):**
  - `reply_head` is its own branch on the trunk: 1×1 conv to 32 channels, BatchNorm, ReLU, flatten, then
    `Linear(2048, 4674)`. It shares only the trunk with the policy.
  - The first version followed KataGo literally: a "new channel" on the policy head's features. The smoke runs from B64
    showed it narrowed the policy at every weight that reached the trunk. Entropy over 15 updates went 0.146 → ~0.132 at
    0.15, → 0.105 at 0.5 and → 0.091 at 1.5, against flat (0.150 → 0.144) at 0. At 1.5 the gradient norm also rose
    above the clip and the KL guard fired almost every update.
  - The hypothesis is that predicting replies enlarged the shared 32-channel features, which scaled up the policy
    logits. A separate branch tests that.
- **Separate gradient clip for the head (added 2026-10-13 after the smoke runs):** with its own branch the policy stayed
  wide (entropy 0.142 → 0.142 at 1.5), but the total gradient norm was 2-3, over the clip of 1. The shared clip then
  halved PPO's step (KL per update 0.003-0.01, against 0.012). The head's parameters are now clipped separately, and
  `grad_norm` covers the rest, so it stays comparable with B64L.
- **Chosen weight: `reply_aux_coef` 1.0.** A 15-update smoke from B64 gave a gradient share of 0.15-0.4, entropy
  0.14-0.16, grad norm about 0.4, KL about 0.012, one KL stop and `reply_top1` 0.35 → 0.40, all level with the coef-0
  control.
- **Zero init (final layer):** the head starts uniform, so its first gradients move only the head. The trunk feels the auxiliary
  loss only as the head becomes informative. Ablating it with a fresh random head would shock the trunk at update 1.
- **Targets:** built once per rollout. For every step t < T−1, `reply_action[t] = steps[t+1].action`,
  `reply_mask[t] = steps[t+1].legal_mask` and `reply_valid[t] = ~steps[t].done`. At t = T−1 the target is invalid.
  They pass through `_gather_side(extra=...)`, so they align with the learner rows of both colours.
- **Loss:**
  - CE = −log softmax(masked reply logits)[reply_action], averaged over the valid rows of the minibatch;
  - it is added as `reply_aux_coef × CE` to the same `total` that PPO's terms go into, before `backward`;
  - a minibatch with no valid row adds 0.
- **`reply_aux_coef`:**
  - It scales how hard the auxiliary target pulls the shared features.
  - At 0 there is no head and nothing changes.
  - Too large, and it behaves like rehearsal at 0.5: the trunk serves the side task and the policy learns slower.
    KataGo bounds it by gradient share (10-40% of the main terms).
  - Too small, and the head learns but the trunk is untouched.
  - The start is 0.15. The smoke run reads `reply_grad_ratio` and sets the final value.
- **`reply_grad_ratio`:**
  - computed on the first minibatch of each update only, so the cost is one extra `autograd.grad` per update;
  - over the trunk parameters (`conv_input`, `res_tower`);
  - ‖∇(coef·CE)‖ / ‖∇(PPO policy + value + entropy terms)‖.
- **Data cost:** the reply mask is 4674 booleans per row. At about 4k rows per update that is about 19 MB, which is fine.
- **Experiment:** `experiments/reply-aux/run.sh`.
  - `SMOKE` runs 5 updates and reports ratio, CE and top-1.
  - `AUX64` runs B64 + 600 with `reply_aux_coef` set from the smoke run, then:
    - gift audits of AUX64 and B64L at seed 2 with 40 games per colour;
    - ladders at seeds 0 and 1;
    - 400 games each vs B64L and B64.

## Risks / Trade-offs

- **The head learns but the play does not change.** That is likely, and KataGo calls the effect "modest". The result
  then becomes a lesson about where features come from.
- **Reply targets are partly the learner's own moves** on shared self-play boards. The head then learns to predict
  itself one ply later. That is still "what happens after I move", but it is less informative than a different
  opponent.
- **A shift in the gradient balance could slow the PPO step** (the rehearsal lesson). The ratio log and the smoke run
  are the guard.
- **The gift audit is small.** 40 games per colour are still noisy (about ±1 gift per 100). That is why both arms are
  audited at the same new seed.
