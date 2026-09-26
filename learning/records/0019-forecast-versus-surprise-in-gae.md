# 0019 — GAE carries two things backwards: the critic's forecast and the surprise

Date: 2026-09-25/26. Workshop 1, task "gae". Type: trace by hand (corrected misconceptions).

## What went wrong first

The owner's first `gae_single` carried one variable and used it in both places:
`delta = r + gamma*next_value - A` and `A = delta + gamma*lam*next_value`. Asked why, the
question was "why is A equal to V(t+1)?" — the advantage of the next step and the value of the
next step had merged into one idea. Two further misreadings followed in the hand trace: the
bootstrap was attached to the *first* step, and the last step's delta multiplied the reward into
the discounted value (`3*0.99*0.5`) instead of adding three terms.

## What was corrected, in the owner's working

After the distinction "V(t+1) is a forecast made before anything happened; A(t+1) is how much
the game actually beat that forecast" the owner rewrote the trace with the bootstrap on the last
step and three added terms (`d2 = 3 + 0.99*10 - 0.5 = 12.4`), then fixed the loop so `A` on the
right-hand side is the previous iteration's `A` and `next_value` is refreshed from `values[i]`.
All four GAE checks passed (lambda 0, lambda 1, the 0.95 blend, the hand A_2).

The owner's remaining question, "where do I get A_{t+1} from?", has the answer that makes the
recursion click: from the previous pass of the same loop, which is why it runs backwards and why
`A` starts at 0 (nothing after the rollout's end can surprise you) while `next_value` starts at
the bootstrap (`values[T]`, the entry the array would have had one step later).

## Why it matters

Mixing a forecast into the advantage inflates every advantage by the size of the value estimates:
the policy is then pushed toward positions the critic *likes* rather than positions that *turned
out* well. That is the difference between learning from the value head and learning from the
data, and it is the same confusion as record 0001 (advantage, not return) one level deeper.

## Owner's check (to be answered)

In one sentence: why does `A` start at 0 and not at the bootstrap value?
