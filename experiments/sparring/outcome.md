# Sparring boards (change sparring-boards, 2026-09-29)

Question (owner): do the training opponents fail to take advantage of the learner's mistakes, so that gifts cost
nothing? SPAR puts 3 of 16 boards against Stockfish UCI_Elo 1320 (20 ms/move); pool 5 → 2. Start DATA4_256, +600
updates, recipe otherwise unchanged. Driver `run_spar.sh`. PLAIN (pool 5, no sparring) runs only if SPAR shows an
increase (owner's plan).

## SPAR (10:48-12:47)

Training was healthy all the way:
- no alarm; KL 0.006-0.008, grad norm 0.85-1.24, entropy 0.41-0.44;
- human_top1 0.481-0.488 (DATA4_256 0.487);
- prior_score 0.62-0.77;
- `sparring_score` 0.38 at 50, 0.47 at 300, then 0.40-0.42 at 550-600 (about 30 games per 50 updates, so ±0.09).

Gift probe (100 games per colour; the prior slhi4_256 is scored on the same positions as a position-difficulty
control):

| | DATA4_256 (start) | SPAR (+600) |
|---|---|---|
| vs Stockfish 1320: learner score | 0.29 | 0.43 |
| gifts / 100, played (greedy) | 7.88 (7.73) | **6.82 (6.79)** |
| prior on the same positions, greedy | 8.13 | 7.40 |
| learner minus prior, greedy | −0.40 | −0.61 |
| vs prior: gifts / 100, played | 5.30 | 5.35 |
| vs prior: gifts with positive advantage (lambda 1) | 62% | 71% |
| vs prior: effect size gift vs safe (lambda 1) | +0.01 | +0.07 |

| | DATA4_256 | SPAR |
|---|---|---|
| 400-game ladder | 1206 (1169-1234) | **1287 (1255-1315)** |
| head to head, 200 games | - | SPAR 0.56 |
| gift audit vs 1320 (40 games): material / mate gifts per 100 | 7.5 / 0.8 | 7.7 / 1.5 |
| gift audit: losses with a punished gift | - | 30 / 30 |

Reading:
- **The increase rule is met, but only just.** The gift rate fell by 1.06 per 100 against a threshold of 1.0.
  The ladder rose +81 against a threshold of +80. So PLAIN runs.
- **Most of the gift drop is the positions, not the policy.** The prior, scored on SPAR's own positions, also
  gifts 0.73 less per 100. The learner's margin over the prior improved by only 0.2 per 100. Against the lenient
  prior the gift rate did not move (5.30 → 5.35). The 40-game audit shows no drop either (7.5 → 7.7, noisy).
- **The value head still does not charge gifts against lenient opponents.** The share of gifts with a positive
  advantage rose from 62% to 71%. The learner wins more against the prior, so more moves of every kind get a
  positive advantage. Sparring did not teach the value head that a lost piece matters.
- **Strength against Stockfish rose clearly:** 0.29 → 0.43 in the probe, 1206 → 1287 on the ladder. That is about
  the size of a plain +600 continuation (CONTROL600 +80 per 600 at 2,100). PLAIN decides whether it came from the
  sparring or from the updates, and whether it is specific to Stockfish (the head to head against PLAIN is the
  verdict).

## PLAIN (12:47-14:32) and the verdict

PLAIN is DATA4_256 + 600 with pool 5 and no sparring, otherwise identical. Training was equally healthy: KL
0.006-0.010, grad norm 0.87-1.08, human_top1 0.479-0.489, prior_score 0.64-0.79.

| | DATA4_256 | PLAIN | SPAR |
|---|---|---|---|
| 400-game ladder | 1206 (1169-1234) | 1273 (1241-1302) | 1287 (1255-1315) |
| head to head vs DATA4_256 (200) | - | 0.58 | 0.57 |
| **SPAR vs PLAIN (200)** | | 0.51 | **0.49** |
| vs Stockfish 1320 (probe): learner score | 0.29 | 0.41 | 0.43 |
| gifts / 100 vs Stockfish, greedy | 7.73 | 7.18 | 6.79 |
| prior on the same positions, greedy | 8.13 | 7.38 | 7.40 |
| gifts / 100 vs the prior, greedy | 5.17 | 5.18 | 5.29 |
| vs prior: gifts with positive advantage | 62% | 71% | 71% |

**Verdict: sparring added nothing measurable.**
- SPAR and PLAIN tie head to head (0.49), and the ladders are 14 apart with overlapping intervals.
- On equally difficult positions (the prior gifts 7.38 vs 7.40 on each arm's positions), SPAR gifts 0.4 per
  100 less. That is about one standard deviation of the two measurements combined: not distinguishable.
- The "calmer positions" effect seen in SPAR's first reading comes from the 600 updates themselves: PLAIN
  shows it too (8.13 → 7.38).
- The value head charges gifts in neither arm against the lenient prior (71% of gifts get a positive advantage).
- Likely reasons, as with REFEREE: only 3 of 16 boards carry the signal, the per-move effect is small (effect
  size about −0.1), and PPO moves slowly on rare plies.

**The real result is the data lever again.** The four-month line at 1,200 updates (PLAIN 1273, SPAR 1287) is
already above CONTROL600 (1251 at 2,100 updates, two-month prior).

Per the plan, the adaptive-strength follow-up (tasks 4.2 and 4.3, conditional on SPAR beating PLAIN) is not
built. Best checkpoint by the ladder: SPAR 1287, indistinguishable from PLAIN 1273. PLAIN is the main line to
continue, because it has no engine in training.
