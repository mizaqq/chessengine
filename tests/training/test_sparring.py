import shutil

import chess
import pytest
import torch

from src.envs.open_spiel_vector_env import OpenSpielVectorEnv
from src.training.sparring import SparringBoards, WHITE, BLACK

pytestmark = pytest.mark.skipif(shutil.which("stockfish") is None, reason="needs a stockfish binary")


@pytest.fixture
def boards():
    b = SparringBoards([9, 10, 11], elo=1320, movetime=0.01, seed=0)
    yield b
    b.close()


def test_colour_redrawn_only_on_finished_board(boards):
    before = {i: boards.learner_colour(i) for i in boards.board_ids}
    changed = set()
    for _ in range(50):
        boards.redraw([10])
        changed |= {i for i in boards.board_ids if boards.learner_colour(i) != before[i]}
        assert boards.learner_colour(9) == before[9] and boards.learner_colour(11) == before[11]
    assert changed == {10}                         # 50 fair draws flip board 10 at least once


def test_mask_false_exactly_where_engine_moves(boards):
    boards._colour = {9: WHITE, 10: BLACK, 11: WHITE}
    players = torch.full((16,), WHITE)
    players[11] = BLACK
    mask = boards.learner_mask(players)
    assert mask.tolist() == [True] * 9 + [True, False, False] + [True] * 4


def test_engine_reply_is_legal_after_e4(boards):
    envs = OpenSpielVectorEnv(16)
    envs.reset()
    env = envs.envs[9]
    env.step(next(iter(env.actions_for_uci(["e2e4"]))))
    boards._colour = {9: WHITE, 10: WHITE, 11: WHITE}   # learner White everywhere; only board 9 has Black to move
    players = torch.full((16,), WHITE)
    players[9] = BLACK
    acts = boards.engine_actions(envs, players)
    assert set(acts) == {9}
    assert acts[9] in env.env.get_state.legal_actions()
    board = chess.Board(env.env.get_state.to_string())
    assert board.fen().startswith("rnbqkbnr/pppppppp/8/8/4P3")


def test_elo_below_range_is_clamped():
    b = SparringBoards([0], elo=1000, movetime=0.01)
    try:
        assert b.elo == 1320
    finally:
        b.close()


class _Scripted(torch.nn.Module):
    """One-hot policy on the next scripted move of the side it is asked about (single board)."""

    def __init__(self, env, ucis):
        super().__init__()
        self.env, self.ucis = env, list(ucis)
        self.lin = torch.nn.Linear(1, 1)                  # a parameter, so .to()/device lookups work
        self.conv_input = [self.lin]

    def forward(self, obs, mask=None):
        a = next(iter(self.env.actions_for_uci([self.ucis.pop(0)])))
        probs = torch.zeros(obs.shape[0], 4674)
        probs[:, a] = 1.0
        return probs, torch.zeros(obs.shape[0], 1)


class _ScriptedEngine(SparringBoards):
    def __init__(self, env, ucis):                       # no engine process
        self.board_ids, self._colour, self._rng = [0], {0: WHITE}, __import__("random").Random(0)
        self.env, self.ucis = env, list(ucis)

    def engine_actions(self, envs, players):
        if int(players[0]) == self._colour[0]:
            return {}
        return {0: next(iter(self.env.actions_for_uci([self.ucis.pop(0)])))}


def test_fools_mate_only_learner_plies_enter_the_batch():
    from src.model.training import _collect_rollout
    from src.model.returns import compute_gae_for_model
    from src.training.metrics import MetricsAggregator
    envs = OpenSpielVectorEnv(1)
    env_step = envs.reset()
    env = envs.envs[0]
    model = _Scripted(env, ["f2f3", "g2g4"])
    spar = _ScriptedEngine(env, ["e7e5", "d8h4"])
    metrics = MetricsAggregator()
    rewards = {"win": 2.0, "loss": -2.0, "draw": -0.5}
    steps, _ = _collect_rollout(envs, model, model, env_step, 4, 1, rewards, metrics, oriented=True, sparring=spar)
    learner_white = [bool(s.learner[0]) and int(s.player[0]) == WHITE for s in steps]
    assert learner_white == [True, False, True, False]               # f3, (e5), g4, (Qh4#)
    assert not any(bool(s.learner[0]) for s in steps if int(s.player[0]) == BLACK)
    assert bool(steps[-1].done[0])
    adv, _ = compute_gae_for_model(steps, WHITE, torch.zeros(1), gamma=0.99, lam=1.0,
                                   final_material=torch.zeros(1), shaping_scale=0.0)
    assert adv[2].item() == pytest.approx(0.99 * -2.0)               # g4 carries the loss (old value 0)
    summary = metrics.episode_summary()
    assert summary["sparring_games"] == 1 and summary["sparring_score"] == 0.0
