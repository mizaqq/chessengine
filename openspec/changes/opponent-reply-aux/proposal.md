## Why

Every loss against Stockfish contains a one-move gift. Workshop 7 showed the network *sees* what hangs now (probe AUC
0.99) but does not foresee what its own move leaves hanging. Gifts cost it little in training because its own opponents
rarely punish them. KataGo (Wu 2019, §3.4) adds an auxiliary target that predicts the opponent's reply. The target is
free, because the reply is in the game record, and it pushes the shared features to encode "what happens after I move".

The owner chose this as the first of three new techniques (2026-10-13: "we should try all of them but lets start
with A"; then the auxiliary head, then game-theoretic self-play such as MMD or R-NaD, then population-based training), instead of
scaling the batch further. They agreed to all four recommended design choices ("agreed on recomendations").

## What Changes

- **A reply head** on the shared network: a second linear output on the policy head's features (KataGo: "the policy
  head output[s] a new channel"). It has 4674 logits, is zero-initialised and is never used for play.
- **An auxiliary loss** in the PPO update. On every learner ply whose game continues inside the rollout, the target is
  the move actually played on the next ply on that board: by the learner itself, a pool snapshot or the prior. The loss
  is cross-entropy over the reply's legal moves, weighted by `reply_aux_coef`.
  - The prediction is made from the learner's own position, *before* its move. Predicting from the opponent's position
    would duplicate the policy, because one network plays both colours.
- **Weight by gradient share, not by copying 0.15:**
  - a logged `reply_grad_ratio` gives the size of the auxiliary gradient relative to the main loss's;
  - the smoke run sets `reply_aux_coef` so that the ratio lies in KataGo's 10-40% band. The start is 0.15.
- **Log fields:** `reply_ce`, `reply_top1` and `reply_grad_ratio`.
- **Config:** `reply_aux_coef` (default 0 = off, and no head is built).
- **Experiment AUX64:** B64 + 600 updates at 64 boards with the head. The control is B64L (B64 + 600 at 64 boards
  without it).

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `shared-policy-network`: an optional reply head beside the policy and value heads.
- `policy-update`: an optional auxiliary cross-entropy on the opponent's next move.

## Alternatives considered

- **Predict the reply from the opponent's position.** One network plays both colours, so this is the policy predicting
  itself and teaches nothing. KataGo (Wu 2019, https://arxiv.org/abs/1902.10565, §3.4) predicts from the current turn.
- **Use a search distribution as the target, as KataGo does.** It needs MCTS, which the owner's search-free rule
  excludes. Darkforest (Tian & Zhu 2015, https://arxiv.org/abs/1511.06410) predicted the actual next moves in supervised
  Go, and that is what we do.
- **KataGo's other auxiliary targets** (ownership, score; Wu 2019 §4.1, the largest single gain, 1.65×). These are
  Go-specific. A chess analogue such as material at the game end is possible later.
- **An attacked-squares head** (Wu 2019 §4, KataGo-style board targets). It was rejected after workshop 7's probe: the
  trunk already encodes attacks at AUC 0.99.

## How we will know it worked

- **Gifts:**
  - material gifts per 100 network moves against Stockfish 1320;
  - AUX64 vs B64L, both audited at a new seed with 40 games per colour (B64L's 20-game audit: 5.2; B64: 5.7).
- **Strength:** the ladder at seeds 0 and 1 vs B64L (1391 and 1414, mean about 1402), and 400 games vs B64L and vs B64.
  "Worked" means gifts down by a third or more, or the ladder mean above B64L's by more than 30 with the head-to-head
  ≥ 0.50.
- **The head itself:** `reply_top1` (how often it names the actual reply), `reply_ce` falling, and `reply_grad_ratio`
  inside 10-40%.
- **Health:** KL, entropy and grad norm against B64L's.

Owner's prediction: _not asked (optional)._ Claude's expectation: `reply_top1` around 0.3-0.4, a small or no ladder change
(KataGo calls it "modest but clear" and saw it grow later in long runs), and gifts unchanged or slightly lower.

## What to understand

- Auxiliary tasks: an extra prediction target that shapes the shared features and is never used to act.
- Why the prediction must come from the current position, not the next one, in a network that plays both colours.
- Why the weight is set by gradient share: an auxiliary loss that is too strong becomes a brake (as rehearsal was), and
  one that is too weak does nothing.
- **Outside chess:** free labels already in the logs, such as a recommender predicting the next click or a robot
  predicting its next sensor reading, used as cheap regularisers.

## Impact

- `src/model/chess_model.py`: the optional `reply_head`, and a forward option that returns its logits.
- `src/model/training.py`: the reply targets gathered with each side's plies, the auxiliary loss in `update_model`, and
  the logs.
- `src/entrypoints/train.py`, `src/configs/train_default.yaml`: the `reply_aux_coef` key. Old checkpoints load with a
  fresh head, because the shape-filtered load leaves missing keys at their init.
- Tests in `tests/model/`. New driver `experiments/reply-aux/run.sh`.
