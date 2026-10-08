"""IQL critic and diagnostic (change iql-pretraining): the spec scenarios traced by hand."""
import copy

import chess
import numpy as np
import torch

from scripts.iql_critic import critic_losses, critic_qv, expectile_loss, make_critic, polyak, td_target
from scripts.iql_diagnose import diagnose
from scripts.prepare_games import Sample, encode
from src.model.chess_model import ChessPolicyProbs
from src.model.checkpoints import save_model


def tiny_ckpt(tmp_path):
    torch.manual_seed(0)
    save_model(ChessPolicyProbs(num_filters=8, num_blocks=1).eval(), tmp_path, updates=0)
    return tmp_path


def test_mid_game_target_flips_the_opponents_value():
    y = td_target(torch.tensor([0.0]), torch.tensor([False]), torch.tensor([0.5]), 0.99)
    assert abs(y.item() + 0.495) < 1e-6


def test_terminal_targets_are_the_result():
    y = td_target(torch.tensor([1.0, -0.25]), torch.tensor([True, True]), torch.tensor([0.7, -0.3]), 0.99)
    assert torch.allclose(y, torch.tensor([1.0, -0.25]))


def test_expectile_costs():
    assert abs(expectile_loss(torch.tensor([0.5]), 0.7).item() - 0.175) < 1e-6
    assert abs(expectile_loss(torch.tensor([-0.5]), 0.7).item() - 0.075) < 1e-6


def minimiser(tau):
    grid = torch.linspace(-1, 1, 2001)
    q = torch.tensor([1.0, -1.0])
    losses = torch.stack([expectile_loss(q - v, tau) for v in grid])
    return grid[losses.argmin()].item()


def test_expectile_minimiser_leans_to_better_moves():
    assert abs(minimiser(0.7) - 0.4) < 2e-3
    assert abs(minimiser(0.5)) < 2e-3
    assert abs(minimiser(0.9) - 0.8) < 2e-3


def test_polyak_step():
    online, target = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        online.weight.fill_(0.0); target.weight.fill_(1.0)
    polyak(target, online, 0.005)
    assert abs(target.weight.item() - 0.995) < 1e-7


def test_critic_starts_with_zero_q(tmp_path):
    critic = make_critic(tiny_ckpt(tmp_path))
    q, v = critic_qv(critic, torch.randn(3, 20, 8, 8))
    assert q.shape == (3, 4674) and torch.all(q == 0) and v.shape == (3,)


def test_critic_step_learns_a_terminal_win(tmp_path):
    online = make_critic(tiny_ckpt(tmp_path)); target = copy.deepcopy(online)
    obs = torch.randn(4, 20, 8, 8); action = torch.tensor([0, 1, 2, 3])
    r = torch.tensor([1.0, 1.0, 1.0, 1.0]); last = torch.ones(4, dtype=torch.bool)
    opt = torch.optim.Adam(online.parameters(), lr=1e-2)
    for _ in range(20):
        q_loss, v_loss, _ = critic_losses(online, target, obs, action, r, last, obs, 0.7, 0.99)
        opt.zero_grad(); (q_loss + v_loss).backward(); opt.step()
        polyak(target, online, 0.5)
    q = critic_qv(online, obs)[0].gather(1, action[:, None]).squeeze(1)
    assert q.mean().item() > 0.5


def test_diagnose_reports_the_fields(tmp_path):
    critic = make_critic(tiny_ckpt(tmp_path))
    hanging = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"     # after 1.e4 d5: c8 bishop sees g4
    samples = [Sample(chess.STARTING_FEN, "e2e4", 1, 1.0, 0),
               Sample(hanging, "d1g4", 1, -1.0, 0),                              # queen to g4: Bxg4 wins it
               Sample(hanging, "g1f3", 1, -1.0, 0)]
    data = encode(samples, with_fen=True)
    res = diagnose(critic, data, np.arange(3))
    for k in ("v_explained_variance", "gift_adv_mean", "gift_count", "safe_adv_mean", "safe_count", "gift_minus_safe"):
        assert k in res
    assert res["gift_count"] == 1 and res["safe_count"] == 2


def test_rows_cut_drops_the_cut_games_last_kept_row(tmp_path):
    from scripts.iql_critic import load_transitions
    from scripts.prepare_games import Sample
    import random
    samples = [Sample(chess.STARTING_FEN, "e2e4", 1, 1.0, g, ply=p, last=(p == 2)) for g in (0, 1) for p in range(3)]
    arrays = encode(samples, whole=True)
    np.savez(tmp_path / "t.npz", **arrays)
    d = load_transitions(tmp_path / "t.npz", rows=5)        # game 1 cut after its ply 1
    assert d["rows"].tolist() == [0, 1, 2, 3]               # row 4 (game 1, ply 1) has no successor
