"""Moving-magnet regulariser (change mmd-magnet, Sokota et al. 2023): the spec scenarios."""
import copy
import math

import torch

from src.model.chess_model import ChessPolicyProbs
from src.model.training import magnet_step, prior_kl_to, update_model


class Fixed(torch.nn.Module):
    """Returns the same probabilities for every row (a stand-in policy)."""
    def __init__(self, probs):
        super().__init__()
        self.p = torch.tensor(probs)

    def forward(self, obs, mask=None):
        return self.p.expand(obs.shape[0], -1), torch.zeros(obs.shape[0], 1)


def test_penalty_size():
    mask = torch.tensor([[1.0, 1.0]])
    kl = prior_kl_to(torch.tensor([[0.8, 0.2]]), Fixed([0.5, 0.5]), torch.zeros(1, 20, 8, 8), mask)
    assert abs(kl.item() - (0.8 * math.log(1.6) + 0.2 * math.log(0.4))) < 1e-6
    assert abs(kl.item() - 0.193) < 1e-3 and abs(0.05 * kl.item() - 0.0096) < 1e-4


def test_magnet_step():
    magnet, learner = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        magnet.weight.fill_(1.0); learner.weight.fill_(2.0)
    magnet_step(magnet, learner, 0.02)
    assert abs(magnet.weight.item() - 1.02) < 1e-6


def _net():
    torch.manual_seed(0)
    m = ChessPolicyProbs(num_filters=8, num_blocks=1)
    m.eval()
    return m


def _batch(n=4, n_legal=20):
    mask = torch.zeros(n, 4674); mask[:, :n_legal] = 1
    return {"obs": torch.rand(n, 20, 8, 8), "legal_mask": mask, "action": torch.zeros(n, dtype=torch.long),
            "old_log_prob": torch.full((n,), -math.log(n_legal)), "old_value": torch.zeros(n), "adv": torch.randn(n),
            "target": torch.zeros(n), "num_legal": torch.full((n,), float(n_legal)), "noisy": torch.zeros(n, dtype=torch.bool)}


def test_magnet_equal_to_learner_gives_zero_and_gets_no_gradient():
    m = _net()
    magnet = copy.deepcopy(m)
    for p in magnet.parameters():
        p.requires_grad_(False)
    out = update_model(m, torch.optim.SGD(m.parameters(), lr=0.0), _batch(), magnet_model=magnet, magnet_coef=0.05)
    assert abs(out["magnet_kl"]) < 1e-6
    assert all(p.grad is None for p in magnet.parameters())


def test_coef_zero_and_no_magnet_are_identical():
    b = _batch()
    states = []
    for kw in ({}, {"magnet_model": None, "magnet_coef": 0.0}):
        m = _net()
        out = update_model(m, torch.optim.Adam(m.parameters(), lr=1e-3), dict(b), **kw)
        assert out["magnet_kl"] is None
        states.append({k: v.clone() for k, v in m.state_dict().items()})
    for k in states[0]:
        assert torch.equal(states[0][k], states[1][k]), k
