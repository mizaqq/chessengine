# Small population-based training (2026-10-21, change pbt-small)

4 members at 16 boards from R0 (ladder 1371), 12 rounds of 50 updates. Fitness: 200 games against R0L after each round.
Exploit: the lowest copies the highest when the gap is ≥ 0.05. Explore: each of lr, entropy_coef and mmd_alpha × 0.8 or
1.2. Control: the same 4 starting settings and segments, no copying (random search). Jaderberg et al. 2017.

| Arm | Best member (by last score) | Ladder seed 0 | Ladder seed 1 | Mean | Entropy (end) | human_top1 |
|---|---|---|---|---|---|---|
| CONTROL | m0 (lr 1.6e-4, entropy 0.017, α 0.035; score 0.53) | 1377 | 1402 | ~1390 | 0.176 | 0.406 |
| **PBT** | m0 (lr 5e-5, entropy 0.011, α 0.039; score 0.52) | 1410 | 1447 | **~1428** | 0.153 | 0.417 |

PBT vs CONTROL head to head: **0.55** over 400 games (seed 109, `matrix_FINAL.json`). For reference, the 16-board
plateau was about 1360 (R0L 1359).

## What the population did
- **6 copies in 11 rounds** (rounds 2, 4, 8, 9, 10, 11). Every one passed the 0.05 guard, with gaps 0.06-0.12.
- **The top member changed 5 times** (2, 1, 0, 0, 0, 0, 1, 0, 3, 3, 0, 0). Some of that is noise: the gaps that
  triggered copies are near the ±0.05 match noise.
- **It lowered the learning rate by itself.**
  - The population mean lr went from 1.23e-4 to 0.81e-4 by round 5, and to 0.51e-4 at round 12 (about 0.4×).
  - Every winner that was copied had a below-average lr, and the final members sit at 4-7e-5.
  - That echoes the paper's finding that populations "discover" learning-rate decay.
- **Entropy cost and α barely moved.** Entropy stayed at 0.009-0.013 and α at 0.03-0.05; their drift is within the
  0.8/1.2 random walk.

## Readings
- **It meets its rule at face value:** the ladder gap is +33 at seed 0 and +45 at seed 1, both above 30, and the head
  to head is 0.55.
- **But read it carefully:**
  - each arm's "best" was picked by one 200-game score, so selection noise favours whichever arm got lucky;
  - it is one run per arm;
  - and the 400-game match is good to only about ±0.05.
  - The ladder gap is the more trustworthy part, since it agrees at both seeds.
- **Both arms beat the 16-board plateau.** Even the control's best is ~1390, above R0L's 1359. The segment restarts (a
  fresh magnet and fresh pool snapshots every 50 updates) plus `mmd_alpha` are confounds shared by both arms. So neither
  arm compares directly with the earlier long runs.
- **The clearest finding is the learning rate.** The population moved from about 1.2e-4 to about 5e-5, and it was the
  arm that did so that came out stronger. That fits the noise story from the batch work: a smaller step jitters less, as
  a bigger batch does. It is a direct, cheap hypothesis to test without PBT, for example B128's recipe at lr 5e-5.
- **Cost:** PBT took 4.9 h. The control took 20.2 h for less work (no fitness matches until the last round); the cause
  was not investigated (machine load or sleep). The final evaluation took 0.65 h.
- **Verdict:** a provisional positive, and its likely mechanism is a lower learning rate. PBT itself stays a tool (`scripts/pbt.py`), not part
  of the recipe. The next test is the learning rate directly.

**Follow-up (2026-10-22):** B128's recipe at lr 5e-5 (B128LR5) laddered ~1414 against B128's ~1476 (three seeds each).
The lower lr found at 16 boards does not transfer to 128 boards, where the gradient is already smooth. See
`experiments/batch/outcome.md`.
