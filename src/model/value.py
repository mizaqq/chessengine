"""Value targets and losses (change value-learning, 2026-09-30).

`value_bins` 1 is the AlphaZero-style scalar head regressed with MSE. With m > 1 bins the head
outputs logits over equal-width bins on [value_min, value_max] and is trained with HL-Gauss
(Farebrother et al. 2024, "Stop Regressing"): cross-entropy against the mass a Gaussian
N(target, sigma^2) puts in each bin, sigma = sigma_ratio x bin width ("we set sigma/bin = 0.75
... which distributes mass to approximately 6 locations"); V is the expected bin centre.
"""
import math

import torch
import torch.nn.functional as F


def bin_edges(m: int, vmin: float, vmax: float, device=None) -> torch.Tensor:
    return torch.linspace(vmin, vmax, m + 1, device=device)


def bin_centres(m: int, vmin: float, vmax: float, device=None) -> torch.Tensor:
    e = bin_edges(m, vmin, vmax, device)
    return (e[:-1] + e[1:]) / 2


def hl_gauss_target(target: torch.Tensor, m: int, vmin: float, vmax: float, sigma_ratio: float = 0.75) -> torch.Tensor:
    """[N] scalar targets -> [N, m] target distributions (clipped to the range, renormalised)."""
    edges = bin_edges(m, vmin, vmax, target.device)
    sigma = sigma_ratio * (vmax - vmin) / m
    t = target.clamp(vmin, vmax).unsqueeze(-1)
    cdf = 0.5 * (1 + torch.erf((edges - t) / (sigma * math.sqrt(2))))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def value_loss(value: torch.Tensor, value_logits, target: torch.Tensor, model) -> torch.Tensor:
    """MSE on the scalar value (1 bin) or HL-Gauss cross-entropy on the logits (m bins)."""
    m = int(getattr(model, "value_bins", 1))
    if m <= 1 or value_logits is None:
        return (value.squeeze(-1) - target).pow(2).mean()
    p = hl_gauss_target(target.to(value_logits.device), m, model.value_min, model.value_max, model.value_sigma_ratio)
    return -(p * F.log_softmax(value_logits, dim=-1)).sum(-1).mean().to(target.device)
