# Value learning (change value-learning, 2026-09-30)

Question: does better value learning help? The two arms are single-network PPG (Cobbe et al. 2021) and an
HL-Gauss value head (Farebrother et al. 2024, warm-started from the scalar head). Both start from PLAIN2 (1318)
and run +600 updates with the recipe unchanged. Driver `run_value.sh`. Claude's expectation beforehand: value
metrics up, strength roughly flat, gifts unchanged.

## Results

| | PLAIN2 (start) | PPG (+600) | HLG (+600) |
|---|---|---|---|
| explained variance over the run (every 50 updates) | 0.60 at the start of both runs | 0.59-0.66, no trend | 0.54-0.65, no trend |
| calibration vs prior: corr(V, return) | 0.48 | 0.46 | 0.45 |
| calibration vs prior: mean V vs actual return | +0.15 vs +0.64 | +0.08 vs +0.83 | +0.08 vs +0.71 |
| **head to head vs PLAIN2 (200)** | - | **0.52** | **0.55** |
| **400-game ladder** | 1318 (1287-1347) | **1322 (1292-1350)** | **1295 (1264-1325)** |
| gifts / 100 vs Stockfish, greedy (prior on the same positions) | 6.87 (7.54) | 6.61 (7.59) | 6.49 (7.32) |
| vs prior: gifts with positive advantage | 71% | 76% | 66% |
| human_top1 at 600 | 0.476 | 0.471 | 0.470 |
| training time, 600 updates | ~80 min | 156 min | 75 min |

PPG's auxiliary phases held the policy (ppg_policy_kl 0.0016-0.0027 per phase) and the run was healthy (KL
0.007-0.012, grad norm 0.91-1.38). HLG was healthy too, with a lower grad norm (0.67-0.76).

**Verdict: both null.** Neither meets the increase rule (head to head >= 0.56 or ladder > 1363), so PLAIN3 is not
run. Claude's expectation was wrong on the value metrics: they did not improve either.

Reading:
- **Explained variance stays around 0.6 whatever the loss** (MSE, PPG's extra value epochs, HL-Gauss). This looks
  like a ceiling set by the targets, not by the learner. The lambda-1 targets are single-game outcomes of sampled
  play, and the same position leads to wins and losses by chance. More value fitting cannot explain that noise.
- **The calibration gap against the prior is unchanged.** V still predicts the result against the average
  training opponent (mean +0.08) while the learner actually scores +0.71 to +0.83 against the prior. This is
  missing information (which opponent is on the board), not a learning failure. No loss can fix it.
- **Gifts are unchanged** on equal positions (learner minus prior −0.67 / −0.98 / −0.83).
- PPG doubled the training time for nothing measurable.

Implication: the value head is limited by what it is told, and by the noise of single-game outcomes. The two
remaining candidates on the value side attack exactly that:
- an opponent-aware value (tell V who it faces);
- lower-variance targets (lambda < 1, or averaging several continuations).
The first is cheap and was noted as a follow-up in the proposal.
