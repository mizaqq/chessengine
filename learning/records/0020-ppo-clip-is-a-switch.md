# 0020 — The PPO clip is a switch, not a dimmer: the gradient is the full advantage or exactly zero

Date: 2026-09-26. Workshop 1, tasks "ppo_loss" and "diagnostics". Type: trace by hand.

## What was observed

The owner's first answer marked all four samples as having a gradient, with the correct
*values* of the surrogate written beside them (2.4, 2.2, -0.8, -0.9) — the numbers were right,
the last step (does this number still depend on the ratio?) was missing. The question "how is it
that an advantage of 1.2 doesn't move the gradient?" exposed the model: a clamped ratio sitting at
its stop is a constant, and nudging the ratio no longer changes it.

## What the owner then did

Marked s1 (+2, ratio 1.5) and s3 (-1, ratio 0.5) as zero-gradient and the two in-band samples as
live, matching autograd; wrote `clip_fraction` as "share of samples the clamp changed"
(`clamp(ratio) != ratio`), which is the health dial used in workshops 5-6; wrote the surrogate
itself correctly once the trailing `, ratio` (a tuple, copied from the engine) was removed.

The piecewise picture that settled it: for A > 0 the objective is 2r up to r = 1.2 then flat at
2.4; for A < 0 it is -r down to 0.8 then flat at -0.8. Slope A or slope 0, never in between; the
`min` chooses the flat piece only once the ratio has moved *past the stop in the helpful
direction*, and keeps the sloped piece whenever the ratio went the wrong way.

## Why it matters

Four passes over one rollout are safe because each sample can contribute at most one band-width
of push before it goes silent; the clip fraction reads how many have. A clip fraction of 0.2+
(workshop 5's blow-ups) means the policy left the band before the clip could hold it, which is why
the project also has `target_kl` as a hard stop.

## Owner's check (to be answered)

What does the four-sample table look like with eps = 0, and what does that do to reuse of the
rollout?
