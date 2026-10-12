# Random Network Distillation (2026-10-12, change rnd-exploration)

RND64 = R0 + 600 with B64's layout (64 boards), rehearsal 0, gae_lambda 0.95, plus a novelty bonus `rnd_coef` 0.5
per learner move (Burda et al. 2018). Control: B64 (the same without the bonus).

| Arm | Ladder (95%) | vs SF 1320 / 1400 | Entropy (end) | human_top1 | Gifts /100 vs SF 1320 | Time per update |
|---|---|---|---|---|---|---|
| R0 (start) | 1371 (1340-1403) | — | 0.20 | 0.418 | 6.7 | — |
| B64 | 1401 (1371-1433) | 0.56 / 0.555 | 0.15 | 0.416 | 5.7 | 16.8 s |
| **RND64** | 1400 (1368-1435) | 0.60 / 0.51 | 0.15 | 0.420 | 5.7 | 18.0 s |

Matrix (400 games per pairing, seed 79, `matrix_RND64.json`): RND64 vs B64 **0.43**, RND64 vs R0 0.60, B64 vs R0 0.60.

RND dials (first 30 updates → last 100):
- normalised novelty per move 0.007 → 0.003;
- bonus per game 0.08 → 0.03 (a win is +2);
- predictor loss 4e-4 → 1e-4;
- `distinct_positions` 0.985 → 0.973 (the 5-update no-RND smoke baseline was about 0.98).

## Readings
- **RND did not help.** The ladder is level with B64 (1400 vs 1401). Head to head it lost 0.43 over 400 games, about
  2.8 SE below even, while it beat R0 exactly as much as B64 did (0.60). The rule (≥ 0.54 vs B64) is not met.
- **The bonus was small, and it got smaller.** Claude expected about 0.4 per game at the start, from the smoke run. It
  was 0.08 over the first 30 updates and about 0.03 after that, around 1.5% of a win. The predictor learned the
  positions self-play keeps visiting, as RND is meant to, so most moves stopped looking novel.
- **Exploration did not change.** Entropy (0.15) and the share of distinct positions in a rollout match B64's. The
  gift rate is the same (5.7 per 100). Whatever the 0.43 is, it is not a broader policy.
- **Is 0.43 harm or noise?** It is one run and one match. The ladder says level, and a bonus of about 0.03 per game is
  hard to tie to a loss of 50 Elo. The likelier reading is "no effect" plus an unlucky match, but it cannot be called
  a gain.
- **Why the paper's result did not transfer:**
  - Montezuma's Revenge has almost no extrinsic reward, so novelty is the only signal. Here every game ends in a
    result, and self-play already gives a fresh opponent every game.
  - Burda et al. use a separate intrinsic value head with its own discount (non-episodic). Ours folds the bonus into
    the one reward. That is simpler, but the bonus then also bends the value targets.
  - In chess the positions are almost all new anyway (97-98% distinct within a rollout). Novelty separates little.
- **Verdict:** rejected at this scale. `rnd_coef` stays 0 by default. Best checkpoint stays B64 (1401).
