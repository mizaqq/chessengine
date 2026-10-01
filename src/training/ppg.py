"""Phasic Policy Gradient, single-network variant (change value-learning; Cobbe et al. 2021).

Policy phase: the regular PPO update with the value gradient detached at the shared trunk ("we detach
the value function gradient at the last layer shared between the policy and value heads"). Auxiliary
phase, every `interval` updates: `epochs` x `minibatches` steps over the learner plies of the last
`interval` updates, minimising value loss through all parameters plus
`beta_clone * KL(pi_start || pi_theta)`, pi_start = the policy when the phase begins ("we optimize the
auxiliary objective while otherwise preserving the original policy"). Paper defaults: N_pi 32,
E_aux 6, beta_clone 1, 16 minibatches per aux epoch.
"""
import copy
from typing import Dict, List

import torch

from src.model.value import value_loss


class PPGBuffer:
    def __init__(self):
        self.parts: List[Dict[str, torch.Tensor]] = []

    def add(self, batch) -> None:
        if batch is None:
            return
        self.parts.append({k: batch[k].detach().cpu() for k in ("obs", "legal_mask", "target")})

    def __len__(self) -> int:
        return sum(int(p["obs"].shape[0]) for p in self.parts)

    def cat(self) -> Dict[str, torch.Tensor]:
        return {k: torch.cat([p[k] for p in self.parts]) for k in ("obs", "legal_mask", "target")}

    def clear(self) -> None:
        self.parts = []


def _kl(p_start, p, legal):
    """Mean KL(p_start || p) over legal moves."""
    ls = torch.log(p_start.clamp_min(1e-12))
    lp = torch.log(p.clamp_min(1e-12))
    return (torch.where(legal.bool(), p_start * (ls - lp), torch.zeros_like(p))).sum(-1).mean()


def aux_phase(model, optimizer, buffer: PPGBuffer, *, epochs=6, minibatches=16, beta_clone=1.0,
              grad_clip=1.0, generator=None) -> Dict[str, float]:
    """One auxiliary phase over the buffer; returns the last epoch's mean value loss and policy KL."""
    if len(buffer) == 0 or epochs <= 0:
        return {"ppg_value_loss": None, "ppg_policy_kl": None}
    data = buffer.cat()
    n = data["obs"].shape[0]
    start = copy.deepcopy(model).eval()
    for p in start.parameters():
        p.requires_grad_(False)
    last_v, last_kl = [], []
    for epoch in range(epochs):
        perm = torch.randperm(n, generator=generator)
        ev, ek = [], []
        for idx in torch.tensor_split(perm, min(minibatches, n)):
            obs, legal, target = data["obs"][idx], data["legal_mask"][idx], data["target"][idx]
            with torch.no_grad():
                p_start, _ = start(obs, legal)
            probs, value, v_logits = model(obs, legal, return_value_logits=True)
            vl = value_loss(value, v_logits, target, model)
            kl = _kl(p_start, probs, legal)
            loss = vl + beta_clone * kl
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()), max_norm=grad_clip)
            optimizer.step()
            ev.append(vl.item()); ek.append(kl.item())
        last_v, last_kl = ev, ek
    return {"ppg_value_loss": sum(last_v) / len(last_v), "ppg_policy_kl": sum(last_kl) / len(last_kl)}
