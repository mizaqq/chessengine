"""Replay of recent rollouts (change vtrace-replay): buffer contents, equality with the on-policy batch when
nothing is stale, and the diagnostics."""
from types import SimpleNamespace

import torch
from torch.distributions import Categorical
from torch.testing import assert_close

from src.core.types import StepRecord
from src.model.chess_model import ChessPolicyProbs
from src.model.returns import compute_gae_for_model
from src.model.training import _compute_bootstrap, _concat_batches, _gather_side
from src.training.replay import RolloutReplay

WHITE, BLACK = 1, 0


def model():
    torch.manual_seed(0)
    return ChessPolicyProbs(num_filters=8, num_blocks=1).eval()


def rollout(net, T=6, n=3, seed=1):
    """A synthetic rollout whose stored log-probs and values are the network's own (on-policy)."""
    g = torch.Generator().manual_seed(seed)
    steps = []
    for t in range(T):
        obs = torch.randn(n, 20, 8, 8, generator=g); mask = torch.ones(n, 4674)
        with torch.no_grad():
            p, v = net(obs, mask)
        a = Categorical(probs=p).sample()
        done = torch.tensor([t == T - 1, False, t == 3])
        steps.append(StepRecord(
            player=torch.full((n,), WHITE if t % 2 == 0 else BLACK), obs=obs, legal_mask=mask, action=a,
            old_log_prob=Categorical(probs=p).log_prob(a), old_value=v.squeeze(-1), entropy=torch.zeros(n),
            num_legal=torch.full((n,), 20.0), potential_white=torch.zeros(n), done=done,
            terminal_r_white=torch.where(done, torch.tensor(2.0), torch.tensor(0.0)),
            terminal_r_black=torch.where(done, torch.tensor(-2.0), torch.tensor(0.0))))
    env_step = SimpleNamespace(obs=torch.randn(n, 20, 8, 8, generator=g), current_player=torch.tensor([1, 0, 1]),
                               legal_actions_mask=torch.ones(n, 4674), material=torch.zeros(n))
    return steps, env_step


def test_buffer_keeps_the_last_four():
    net = model(); buf = RolloutReplay(4)
    for u in range(1, 7):
        buf.add(*rollout(net, seed=u), update=u)
    assert [r["update"] for r in buf.rollouts] == [3, 4, 5, 6]
    _, stats = buf.batch(net, gamma=0.99, lam=0.95, shaping_scale=0.0, puzzle_env_mask=torch.zeros(3, dtype=torch.bool))
    assert abs(stats["replay_stale_share"] - 0.75) < 1e-9
    for k in ("replay_rho_mean", "replay_rho_clipped", "replay_stale_share"):
        assert k in stats


def test_fresh_rollout_equals_the_on_policy_batch():
    net = model(); steps, env_step = rollout(net)
    buf = RolloutReplay(4); buf.add(steps, env_step, update=1)
    b, stats = buf.batch(net, gamma=0.99, lam=0.95, shaping_scale=0.0, puzzle_env_mask=torch.zeros(3, dtype=torch.bool))
    gs = []
    for mid in (WHITE, BLACK):
        boot = _compute_bootstrap(env_step, net, net, model_id=mid, oriented=True)
        adv, tgt = compute_gae_for_model(steps, mid, boot, 0.99, 0.95, env_step.material, shaping_scale=0.0)
        gs.append(_gather_side(steps, adv, tgt, mid, torch.zeros(3, dtype=torch.bool)))
    ref = _concat_batches(gs)
    assert_close(b["adv"], ref["adv"], atol=1e-5, rtol=0)
    assert_close(b["target"], ref["target"], atol=1e-5, rtol=0)
    assert_close(b["old_log_prob"], ref["old_log_prob"], atol=1e-5, rtol=0)
    assert_close(b["is_weight"], torch.ones_like(b["is_weight"]), atol=1e-5, rtol=0)
    assert stats["replay_stale_share"] == 0.0


def test_stale_rollout_after_the_policy_moves_gets_capped_weights():
    net = model(); steps, env_step = rollout(net)
    buf = RolloutReplay(2); buf.add(steps, env_step, update=1)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    buf.add(*rollout(net, seed=9), update=2)
    b, stats = buf.batch(net, gamma=0.99, lam=0.95, shaping_scale=0.0, puzzle_env_mask=torch.zeros(3, dtype=torch.bool))
    assert torch.all(b["is_weight"] <= 1.0 + 1e-6)
    assert stats["replay_rho_mean"] < 1.0 and stats["replay_stale_share"] > 0
