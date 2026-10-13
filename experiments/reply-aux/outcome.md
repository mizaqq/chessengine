# Opponent-reply auxiliary head (2026-10-13, change opponent-reply-aux)

AUX64 = B64 + 600 updates at 64 boards. It adds a reply head on its own trunk branch, with its own gradient clip and
`reply_aux_coef` 1.0, set from the smoke runs. Control: B64L (B64 + 600, the same recipe without the head).

| Arm | Ladder seed 0 | Ladder seed 1 | Mean | Gifts /100 vs SF 1320 (seed 2, 80 games) | Entropy (end) | human_top1 | KL stop |
|---|---|---|---|---|---|---|---|
| B64 (start) | 1401 | — | 1401 | — | 0.15 | 0.418 | — |
| B64L (control) | 1391 | 1414 | ~1402 | 5.19 | 0.137 | 0.413 | rare |
| **AUX64** | 1319 (1288-1348) | 1312 (1281-1341) | **~1315** | 4.96 | **0.101** | 0.386 | 37% of updates |

Matrix (400 games per pairing, seed 97, `matrix_AUX64.json`): AUX64 vs B64 **0.35**, AUX64 vs B64L **0.40**, B64L vs B64
0.53.

The head over the run:
- `reply_top1` 0.35 → 0.65;
- `reply_ce` 2.4 → 1.2;
- `reply_grad_ratio` 0.2 → 0.4-0.5, which ended at or above the top of the 10-40% band.

## Readings
- **Harmful.** AUX64 lost about 85 points against its own start on two ladders, and 0.35 / 0.40 head to head over 400
  games each. This is the clearest loss of any technique tried.
- **Gifts did not change:** 4.96 vs 5.19 per 100, within noise. The head did not teach the foresight it was meant to.
- **The policy narrowed over the long run.** The 15-update smoke had entropy flat. Over 600 updates it fell from 0.15
  to 0.10 (the control ended at 0.137). The KL guard fired in 37% of updates, and human_top1 fell to 0.386.
- **A likely mechanism (a hypothesis, not tested):**
  - On self-play boards the "opponent's reply" is the learner's own next move, so the head learns to predict the
    learner itself.
  - That target gets easier as the policy gets more predictable, so the auxiliary loss rewards trunk features that make
    the policy sharper.
  - `reply_top1` climbing to 0.65 and the gradient share rising to 0.5 while entropy fell fit that.
  - KataGo's target is a search distribution, not a sampled self-move. That is a different signal.
- **Smoke runs can miss a slow drift.** 15 updates showed every dial healthy. The narrowing only appeared over hundreds of
  updates (compare workshop 5: offline probes missing a feedback loop).
- **Verdict:** rejected. `reply_aux_coef` stays 0 by default. A fair follow-up, if ever wanted, would use only replies
  by a *different* player (pool, prior and Stockfish boards). That removes the self-prediction loop. Best checkpoint
  stays B128.
