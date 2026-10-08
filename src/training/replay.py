"""Replay of the last K rollouts with V-trace targets and decoupled PPO weights (change vtrace-replay;
Espeholt et al. 2018, Hilton et al. 2021).

Each update the newest rollout is added and the buffer keeps the last K. Before the update the current network
(pi_start) re-evaluates every stored ply and bootstrap; `compute_vtrace_for_model` turns the stored behaviour
log-probabilities mu into capped ratios. The batch it returns has `old_log_prob` = log pi_start (the proximal
policy the clip and KL stop are measured from), `old_value` = V_start, and `is_weight` = min(rho_bar, pi_start/mu).
"""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch.distributions import Categorical

from src.model.returns import compute_vtrace_for_model

WHITE, BLACK = 1, 0


class RolloutReplay:
    def __init__(self, k: int, rho_bar: float = 1.0, c_bar: float = 1.0):
        if k < 1:
            raise ValueError(f"replay_rollouts must be >= 1, got {k}")
        self.k, self.rho_bar, self.c_bar = k, rho_bar, c_bar
        self.rollouts = deque(maxlen=k)

    def add(self, steps_data, env_step, update: int):
        boot = SimpleNamespace(obs=env_step.obs.clone(), current_player=env_step.current_player.clone(),
                               legal_actions_mask=env_step.legal_actions_mask.clone())
        self.rollouts.append({"steps": steps_data, "boot": boot, "material": env_step.material.clone(),
                              "update": update})

    def __len__(self):
        return len(self.rollouts)

    @torch.no_grad()
    def _evaluate(self, model, steps):
        """log pi_start(a) and V_start for every row of every step (one forward over the rollout)."""
        n = steps[0].obs.shape[0]
        obs = torch.cat([s.obs for s in steps]); mask = torch.cat([s.legal_mask for s in steps])
        action = torch.cat([s.action for s in steps])
        logp, vals = [], []
        for start in range(0, obs.shape[0], 1024):
            p, v = model(obs[start:start + 1024], mask[start:start + 1024])
            logp.append(Categorical(probs=p).log_prob(action[start:start + 1024])); vals.append(v.squeeze(-1))
        logp, vals = torch.cat(logp), torch.cat(vals)
        return list(logp.split(n)), list(vals.split(n))

    def batch(self, model, *, gamma, lam, shaping_scale, puzzle_env_mask):
        """The V-trace batch over all stored rollouts plus diagnostics (`replay_rho_mean`, `replay_rho_clipped`,
        `replay_stale_share`)."""
        from src.model.training import _compute_bootstrap, _concat_batches, _gather_side
        parts, stale_n, total_n = [], 0, 0
        newest = self.rollouts[-1]["update"]
        for ro in self.rollouts:
            steps = ro["steps"]
            logp, vals = self._evaluate(model, steps)
            log_ratio = [lp - s.old_log_prob for lp, s in zip(logp, steps)]
            fresh = [replace(s, old_log_prob=lp, old_value=v) for s, lp, v in zip(steps, logp, vals)]
            for mid in (WHITE, BLACK):
                boot = _compute_bootstrap(ro["boot"], model, model, model_id=mid, oriented=True)
                adv, tgt, rho = compute_vtrace_for_model(
                    steps, mid, boot, gamma, lam, ro["material"], values=vals, log_ratio=log_ratio,
                    rho_bar=self.rho_bar, c_bar=self.c_bar, shaping_scale=shaping_scale)
                ratio = [torch.exp(lr) for lr in log_ratio]
                g = _gather_side(fresh, adv, tgt, mid, puzzle_env_mask, extra={"is_weight": rho, "is_ratio": ratio})
                if g is None:
                    continue
                m = g["obs"].shape[0]
                total_n += m
                if ro["update"] != newest:
                    stale_n += m
                parts.append(g)
        b = _concat_batches(parts)
        if b is None:
            return None, {}
        stats = {"replay_rho_mean": b["is_weight"].mean().item(),
                 # tolerance: a fresh ply's ratio is 1 up to float noise
                 "replay_rho_clipped": (b["is_ratio"] > self.rho_bar * (1 + 1e-3)).float().mean().item(),
                 "replay_stale_share": stale_n / total_n if total_n else 0.0,
                 "replay_rollouts": len(self.rollouts)}
        del b["is_ratio"]
        return b, stats
