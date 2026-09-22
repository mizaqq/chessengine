"""Rehearsal loss and fixed-set human evaluation (openspec/changes/rehearsal-ppo)."""
import numpy as np
import torch

from src.eval.human import evaluate_human
from src.model.chess_model import ChessPolicyProbs
from src.model.training import update_model
from src.training.opponent_pool import freeze
from src.training.rehearsal import HumanPositions, human_ce
from tests.model.test_ppo_update import FixedPolicy, _three_move_batch


class ThreeMoveSet:
    """A rehearsal set whose every position has legal moves 0, 1, 2 and human move 1."""
    def sample(self, n):
        mask = torch.zeros(n, 4674); mask[:, :3] = 1.0
        return torch.zeros(n, 20, 8, 8), mask, torch.ones(n, dtype=torch.long)


def test_rehearsal_ce_matches_hand_value_and_pulls_toward_human_move():
    policy = FixedPolicy([0.7, 0.2, 0.1])
    opt = torch.optim.SGD(policy.parameters(), lr=0.5)
    out = update_model(policy, opt, _three_move_batch(), epochs=1, minibatches=1, clip_epsilon=0.2,
                       entropy_coef=0.0, value_coef=0.0, rehearsal=ThreeMoveSet(), rehearsal_coef=0.5, rehearsal_batch=4)
    assert abs(out["rehearsal_ce"] - 1.6094) < 1e-3            # -ln 0.2
    assert abs(out["total_loss"] - 0.8047) < 1e-3               # 0.5 x 1.6094, advantages 0
    with torch.no_grad():
        p, _ = policy(torch.zeros(1, 20, 8, 8), _three_move_batch(1)["legal_mask"])
    assert p[0, 1] > 0.2


def test_rehearsal_coef_zero_reports_and_leaves_loss_unchanged():
    a, b = FixedPolicy([0.7, 0.2, 0.1]), FixedPolicy([0.7, 0.2, 0.1])
    out_a = update_model(a, torch.optim.SGD(a.parameters(), lr=0.1), _three_move_batch(), epochs=1, minibatches=1,
                         clip_epsilon=0.2, rehearsal=ThreeMoveSet(), rehearsal_coef=0.0)
    out_b = update_model(b, torch.optim.SGD(b.parameters(), lr=0.1), _three_move_batch(), epochs=1, minibatches=1, clip_epsilon=0.2)
    assert abs(out_a["rehearsal_ce"] - 1.6094) < 1e-3 and out_b["rehearsal_ce"] is None
    assert abs(out_a["total_loss"] - out_b["total_loss"]) < 1e-7 and torch.equal(a.logits, b.logits)


def _packed_npz(tmp_path, n=40):
    from src.envs.open_spiel_env import OpenSpielEnv
    from scripts.prepare_games import encode, Sample
    env = OpenSpielEnv()
    import chess
    board = chess.Board(); samples = []
    for i in range(n):
        move = list(board.legal_moves)[i % board.legal_moves.count()]
        samples.append(Sample(board.fen(), move.uci(), 1 if board.turn else 0, 0.0, 0))
        board.push(move)
        if board.is_game_over():
            board = chess.Board()
    arrays = encode(samples, env)
    p = tmp_path / "h.npz"; np.savez_compressed(p, **arrays)
    return p, arrays


def test_human_positions_sample_and_fixed_subset(tmp_path):
    p, arrays = _packed_npz(tmp_path)
    hp = HumanPositions(p, seed=0)
    obs, mask, action = hp.sample(8)
    assert obs.shape == (8, 20, 8, 8) and mask.shape == (8, 4674) and action.shape == (8,)
    assert all(mask[i, action[i]] == 1 for i in range(8))          # the human move is legal
    f1 = hp.fixed(10, seed=3); f2 = hp.fixed(10, seed=3)
    assert torch.equal(f1[2], f2[2])                              # same rows every call
    hp2 = HumanPositions(p, seed=0, limit=12); assert len(hp2) == 12


def test_prior_evaluates_itself_to_zero_kl(tmp_path):
    p, _ = _packed_npz(tmp_path)
    model = ChessPolicyProbs(num_filters=8).eval()
    fixed = HumanPositions(p, seed=0).fixed(20)
    out = evaluate_human(model, fixed, freeze(model))
    assert out["human_count"] == 20 and abs(out["human_kl_prior"]) < 1e-6 and 0.0 <= out["human_top1"] <= 1.0
    ce, top1 = human_ce(model, *fixed)
    assert ce.item() > 0 and abs(top1.item() - out["human_top1"]) < 1e-6
