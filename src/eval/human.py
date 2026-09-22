"""Fixed-set human-move evaluation (change rehearsal-ppo): the forgetting dial.

`human_top1` = share of a fixed subset of held-out human positions where the network's most
probable legal move is the human move (the prior slhi2_256: 0.48). `human_kl_prior` = mean exact
KL(pi || prior) over legal moves on the same positions. Measured off-policy on purpose: the
learner's own positions are selected by its deviations, so a KL there is not a measure of what it
still knows (experiments/anchor/outcome.md, drift probes 2026-09-22).
"""
import torch

from src.model.training import prior_kl_to


def evaluate_human(model, positions, prior=None, chunk: int = 500):
    """positions: (obs, mask, action) tensors from HumanPositions.fixed(). Returns dict."""
    obs, mask, action = positions
    device = next(model.parameters()).device
    hits, kl_sum = 0, 0.0
    with torch.no_grad():
        for i in range(0, obs.shape[0], chunk):
            o, m, a = obs[i:i + chunk].to(device), mask[i:i + chunk].to(device), action[i:i + chunk].to(device)
            p, _ = model(o, m)
            hits += int((p.argmax(dim=1) == a).sum())
            if prior is not None:
                kl_sum += prior_kl_to(p, prior, o, m).item() * o.shape[0]
    n = obs.shape[0]
    out = {"human_top1": hits / n, "human_count": n}
    if prior is not None:
        out["human_kl_prior"] = kl_sum / n
    return out
