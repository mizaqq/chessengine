# V-trace replay (2026-10-08, change vtrace-replay)

VT4 = R0 + 600 at 16 boards. Each update trains on the newest rollout plus the 3 before it (~4k plies, 75% stale),
with V-trace targets (rho_bar = c_bar = 1, lambda 0.95) and decoupled PPO, 4 epochs × 4 minibatches (B64's 16 steps
on 1k-ply minibatches). Each ply is used 16 times.

| Arm | Games per update | Ladder (95%) | human_top1 | Entropy (end) | KL per update | Grad norm | Time per update |
|---|---|---|---|---|---|---|---|
| R0 (start) | — | 1371 (1340-1403) | 0.418 | 0.20 | — | — | — |
| R0L (+1200, 16 boards) | 1× | 1359 | 0.416 | 0.18 | 0.011-0.013 | 0.86 | 5.5 s |
| B64 (+600, 64 boards) | 4× | 1401 | 0.416 | 0.15 | 0.010-0.013 | 0.41 | 16.8 s |
| **VT4** (+600, 16 boards, K = 4) | 1× | 1366 (1339-1395) | 0.398 | **0.10** | **0.015-0.017** | 0.38-0.46 | 10.9 s |

Replay diagnostics were steady over the run: rho mean 0.93, 16-20% of plies capped, stale share 0.75.

Matrix (400 games per pairing, seed 73, `matrix_VT4.json`): VT4 vs B64 0.40, VT4 vs R0L 0.45, VT4 vs R0 0.47. In the
same round B64 scored 0.55 vs R0L and 0.53 vs R0.

## Readings
- **Replay did not work; it was slightly harmful.** VT4 lost to its own start (0.47) and to R0L (0.45), and clearly to
  B64 (0.40). Its ladder is level with R0.
- **What went wrong:**
  - Each ply was used 16 times. The policy fitted the replayed games harder: KL per update was 0.016, the highest of
    the three arms.
  - Entropy fell from 0.20 to 0.10, the fastest narrowing so far, and human_top1 fell to 0.398.
  - The ratios stayed close to 1 (rho 0.93), so V-trace hardly corrected anything. The data was barely stale in
    policy terms.
  - The problem is not off-policy bias. It is re-using the same games: no new information, more fitting.
- **The lesson for B64:** VT4 had B64's low gradient norm (0.38-0.46 vs 0.41) without B64's gain. So B64's improvement
  did not come from smoother gradients per step. It came from **4× as many independent games per update**. A bigger
  batch helps because it carries more information, not because it averages the same information more.
- **B64 vs R0L, again:** 0.55 here; pooled over three rounds (1,200 games) about 0.55.
