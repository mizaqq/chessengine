## Context

- `scripts/run_experiment.py` trains from a config with `--set` overrides, and saves `model_*.pth`, `optimizer.pth` and
  `run.json` in `--out`. `init_from` resumes from a directory, including its Adam state, and sets the group lr to the
  new `learning_rate`.
- `scripts/eval_matrix.py` plays matches and writes the score table.
- The 16-board recipe from R0: puzzle 3, finishing 4, mid-game 5 and pool 5 boards, λ 0.95, rehearsal 0 and flat lr.
  At 5.5 s per update, a 50-update segment takes about 5 min plus 1-2 min of start-up.

## Goals / Non-Goals

**Goals:** the spec's selection, perturbation and segment loop; the paired control; reproducible starts; a full log.

**Non-Goals:**
- running members in parallel (one GPU);
- league-style member-vs-member opponents;
- evolving the batch size (it changes cost per member).

## Decisions

- **Orchestration by subprocess.** Each segment is a `run_experiment` call with `init_from` = the member's previous
  segment directory, `max_updates` = 50, `learning_rate` = `min_lr` = the member's lr, `entropy_coef` and `mmd_alpha`.
  Each fitness match is an `eval_matrix` call with 100 games per colour. That reuses the tested paths and leaves `src/`
  untouched.
- **A copy means** the next segment of the copying member starts from the copied member's latest directory.
  Optimizer state and weights come along through `init_from`.
- **Settings:**
  - `learning_rate` is the step size. Too high and the policy breaks; too low and it does not learn.
  - `entropy_coef` is the reward for keeping the policy wide. Too high and the play goes random; at 0 the policy
    narrows quickly.
  - `mmd_alpha` is the pull toward the trailing magnet. At 0 it is off; too high and the learner is held in place.
  - Starting values are log-uniform within about ±2× of the current defaults, so all start in a sane range.
- **The gap guard, `min_gap` 0.05:** about 1.4 SE of a 200-game match. It blocks most noise-only copies and still allows
  real gaps through.
- **Known artefacts:** segment restarts clear the opponent-pool snapshots (taken every 50 updates) and the magnet (a fresh
  copy each segment). Both arms share these, so the comparison is fair. Neither arm is comparable to the long runs.
- **Final evaluation:** for each arm, the member with the best last-round fitness. The control is scored in its final
  round only, at the same 200 games.

## Risks / Trade-offs

- **A small population and a noisy fitness:** PBT may copy on luck. The swap frequency is logged to show it.
- **Cost:** PBT is about 12 rounds × 4 × (6.5 min + 3 min for the match), about 7.5 h. The control is about 5 h. The
  final evaluation is about 1.5 h. That is about 14 h in total.
- **16 boards plateau at about 1360** (R0L), so both arms will sit well below B128. This tests PBT itself, not the best
  recipe.
