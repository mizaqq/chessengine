"""Pretraining on human games: behaviour cloning, init from a checkpoint, the value-only phase and the
AWR weights (change awr-pretraining)."""
import math

import torch

from scripts.pretrain_human import awr_weights, explained_variance, loss_terms
from src.model.chess_model import ChessPolicyProbs
from src.model.checkpoints import load_models, save_model


class FixedModel(torch.nn.Module):
    """Returns given probabilities and values, so loss_terms can be traced by hand."""

    def __init__(self, probs, value):
        super().__init__()
        self.probs, self.value = probs, value

    def forward(self, obs, mask=None, detach_value=False):
        return self.probs, self.value[:, None]


def small_model():
    torch.manual_seed(0)
    return ChessPolicyProbs(num_filters=8, num_blocks=1)


def batch(n=4):
    torch.manual_seed(1)
    obs = torch.randn(n, 20, 8, 8)
    mask = torch.ones(n, 4674)
    action = torch.arange(n)
    z = torch.tensor([1.0, -1.0, 0.25, -0.25])[:n]
    return obs, mask, action, z


def test_default_loss_is_behaviour_cloning():
    probs = torch.zeros(2, 4674); probs[0, 0] = 0.5; probs[1, 1] = 0.25
    model = FixedModel(probs, torch.zeros(2))
    loss, ce, mse, _, stats = loss_terms(model, None, None, torch.tensor([0, 1]), torch.tensor([1.0, -1.0]), 0.01)
    assert abs(loss.item() - 1.050) < 1e-3 and abs(mse.item() - 1.0) < 1e-6 and stats == {}


def test_awr_weights_beta_1():
    w, stats = awr_weights(torch.tensor([1.0, -1.0]), torch.tensor([0.0, 0.0]), beta=1.0, max_weight=20)
    assert torch.allclose(w, torch.tensor([1.762, 0.238]), atol=1e-3)
    assert stats["awr_clip_fraction"] == 0.0
    assert abs(stats["awr_raw_weight"] - (math.e + 1 / math.e) / 2) < 1e-4
    assert abs(stats["awr_effective_fraction"] - 0.633) < 1e-3


def test_awr_weights_clipping():
    w, stats = awr_weights(torch.tensor([1.0, -1.0]), torch.tensor([-1.0, 0.0]), beta=0.5, max_weight=20)
    assert torch.allclose(w, torch.tensor([1.987, 0.013]), atol=1e-3)
    assert stats["awr_clip_fraction"] == 0.5


def test_large_beta_is_behaviour_cloning():
    z = torch.tensor([1.0, -1.0, 0.25, -0.25]); v = torch.tensor([-2.0, 2.0, 0.0, 1.0])
    w, stats = awr_weights(z, v, beta=1000.0)
    assert torch.all((w - 1).abs() < 0.01)
    assert abs(stats["awr_effective_fraction"] - 1.0) < 1e-4


def test_awr_loss_weights_the_moves():
    probs = torch.zeros(2, 4674); probs[0, 0] = 0.5; probs[1, 1] = 0.25
    model = FixedModel(probs, torch.zeros(2))
    loss, ce, _, _, stats = loss_terms(model, None, None, torch.tensor([0, 1]), torch.tensor([1.0, -1.0]), 0.0,
                                       awr_beta=1.0)
    expected = (1.762 * math.log(2) + 0.238 * math.log(4)) / 2
    assert abs(loss.item() - expected) < 1e-3
    assert abs(ce.item() - (math.log(2) + math.log(4)) / 2) < 1e-4      # ce stays unweighted
    assert "awr_effective_fraction" in stats


def test_value_only_leaves_the_policy_unchanged(tmp_path):
    model = small_model().eval()
    obs, mask, action, z = batch()
    with torch.no_grad():
        before_p, before_v = model(obs, mask)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(3):
        loss, *_ = loss_terms(model, obs, mask, action, z, 0.01, value_only=True)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        after_p, after_v = model(obs, mask)
    assert torch.equal(before_p, after_p)
    assert not torch.allclose(before_v, after_v)


def test_init_from_checkpoint_keeps_the_policy(tmp_path):
    model = small_model().eval()
    save_model(model, tmp_path, updates=0)
    loaded = load_models(tmp_path)[0].eval()
    obs, mask, _, _ = batch()
    with torch.no_grad():
        assert torch.equal(model(obs, mask)[0], loaded(obs, mask)[0])


def test_explained_variance():
    z = torch.tensor([1.0, -1.0, 1.0, -1.0])
    assert explained_variance(z, z.clone()) == 1.0
    assert abs(explained_variance(z, torch.zeros(4))) < 1e-6


def test_iql_weights_from_the_critic(monkeypatch):
    import scripts.iql_critic as ic
    adv = torch.tensor([0.2, -0.3])
    monkeypatch.setattr(ic, "critic_qv", lambda critic, obs: (torch.zeros(2, 4674), -adv))   # Q 0, V -adv
    probs = torch.zeros(2, 4674); probs[0, 0] = 0.5; probs[1, 1] = 0.25
    model = FixedModel(probs, torch.zeros(2))
    _, _, _, _, stats = loss_terms(model, None, None, torch.tensor([0, 1]), torch.zeros(2), 0.0,
                                   critic=object(), iql_beta=3.0)
    w = awr_weights(adv, torch.zeros(2), 1 / 3.0, 100.0)[0]
    assert torch.allclose(w, torch.tensor([1.635, 0.365]), atol=1e-3)
    assert stats["awr_clip_fraction"] == 0.0


def test_iql_clip_at_100():
    w, stats = awr_weights(torch.tensor([2.0, 0.0]), torch.zeros(2), 1 / 3.0, 100.0)
    assert torch.allclose(w, torch.tensor([1.980, 0.020]), atol=1e-3) and stats["awr_clip_fraction"] == 0.5


def test_iql_critic_stays_frozen(tmp_path):
    from scripts.iql_critic import make_critic
    model = small_model()
    save_model(model.eval(), tmp_path, updates=0)
    critic = make_critic(tmp_path)
    for p in critic.parameters():
        p.requires_grad_(False)
    before = [p.clone() for p in critic.parameters()]
    policy = small_model().train()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    obs, mask, action, z = batch()
    for _ in range(3):
        loss, *_ = loss_terms(policy, obs, mask, action, z, 0.01, critic=critic, iql_beta=3.0)
        opt.zero_grad(); loss.backward(); opt.step()
    assert all(torch.equal(a, b) for a, b in zip(before, critic.parameters()))
