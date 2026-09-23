# 0017 — Forgetting happens where you are not looking; anchors on your own trajectories cannot see it

Date: 2026-09-22. Changes: prior-anchored-selfplay, rehearsal-ppo. Type: diagnose from symptoms.

## What was observed

Every RL arm from the high-Elo prior beat the prior head to head (55-62% over 200 games) and yet
scored no better against Stockfish. Measured on 6,000 fixed held-out human positions, human-move
top-1 fell from 0.481 to 0.431 after 50 PPO updates and to ~0.37 by the time the prior alarm
fired — twice the gain the second month of data had bought. Two KL anchors to the frozen prior
(loss form, coef 0.1; reward form, beta 0.05 and 0.3) did not slow this at all.

## The lesson, in plain words

The anchors measured KL(policy || prior) on the positions the learner itself visited. But the
learner's trajectory is exactly the set of positions where it already deviates, and the human
knowledge being lost lives in positions the learner no longer visits — the opening, quiet
middlegames, anything the narrowing self-play games skip. Nothing pulled there. Catastrophic
forgetting is an off-policy phenomenon; an on-policy regulariser cannot protect off-policy
knowledge. BROAD made it vivid: with zero opening boards, opening play degraded in 50 updates
without a single opening game being trained on.

The remedy that acts where the loss happens is rehearsal: mix the supervised human-move loss on
human positions into every PPO step (InstructGPT's PPO-ptx). Ouyang et al. 2022 report the same
ordering: "mixing in pretraining updates performs better than the simpler solution of increasing
the KL coefficient", which "never fully recovers". With rehearsal 0.5, human top-1 stayed at
0.47-0.48 through 600 updates (0.41 without).

## Measurement corollary

`mean_prior_kl` on the learner's own positions is a selection effect as much as drift: halving
the learning rate halved the per-update KL and left it unchanged. The forgetting dial is top-1 on
a FIXED held-out set (`human_top1`). Likewise the internal win matrix is not strength; the
Stockfish ladder (400 games) is.

## Where else this shape appears

Fine-tuning any pretrained model on a narrow objective (RLHF, domain adaptation): regressions on
the pretraining distribution are invisible to on-task metrics; keep a fixed held-out set from the
original distribution and rehearse it.

Owner's check (to be answered): why could a KL term measured on the learner's own games not stop
the loss of opening knowledge?
