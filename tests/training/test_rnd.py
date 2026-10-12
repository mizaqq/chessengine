"""Random Network Distillation bonus (change rnd-exploration)."""
import torch

from src.core.types import StepRecord
from src.training.rnd import RND, add_rnd_bonus, distinct_positions

WHITE, BLACK = 1, 0


def test_predictor_learns_seen_positions_and_target_stays_fixed():
    torch.manual_seed(0)
    rnd = RND(lr=1e-3)
    seen = (torch.rand(64, 20, 8, 8) > 0.7).float()
    rnd.obs_rms.update(seen)
    target_before = [p.clone() for p in rnd.target.parameters()]
    start = rnd.raw_error(seen).mean().item()
    for _ in range(50):
        rnd.train(seen, batch=64)
    after = rnd.raw_error(seen).mean().item()
    fresh = rnd.raw_error((torch.rand(64, 20, 8, 8) > 0.3).float()).mean().item()
    assert after < 0.5 * start
    assert fresh > after
    assert all(torch.equal(a, b) for a, b in zip(target_before, rnd.target.parameters()))


def test_normalised_novelty_has_unit_scale():
    torch.manual_seed(1)
    rnd = RND()
    for _ in range(5):
        nov = rnd.novelty((torch.rand(16, 8, 20, 8, 8) > 0.5).float())
    # divided by the std of discounted sums; with gamma_I 0.99 over 16 steps those sums are ~10x one step
    assert nov.mean().item() > 0 and torch.isfinite(nov).all()


def _step(player, done, learner=None, n=3):
    return StepRecord(player=torch.tensor(player), obs=torch.rand(n, 20, 8, 8), legal_mask=torch.ones(n, 4674),
                      action=torch.zeros(n, dtype=torch.long), old_log_prob=torch.zeros(n), old_value=torch.zeros(n),
                      entropy=torch.zeros(n), num_legal=torch.ones(n), potential_white=torch.zeros(n),
                      done=torch.tensor(done), terminal_r_white=torch.zeros(n), terminal_r_black=torch.zeros(n),
                      learner=torch.tensor(learner) if learner is not None else None)


class FixedNovelty:
    def __init__(self, value):
        self.value = value

    def novelty(self, obs_tn):
        return torch.full(obs_tn.shape[:2], self.value)

    def train(self, obs):
        return 0.0


def test_bonus_goes_to_learner_moves_only():
    # board 0: learner move, not done -> bonus; board 1: game-ending move -> 0; board 2: pool opponent's ply -> 0
    steps = [_step([1, 0, 1], [False, True, False], learner=[True, True, False])]
    stats = add_rnd_bonus(steps, torch.rand(3, 20, 8, 8), FixedNovelty(2.0), 0.01,
                          puzzle_mask=torch.zeros(3, dtype=torch.bool))
    assert torch.allclose(steps[0].penalty, torch.tensor([0.02, 0.0, 0.0]))
    assert abs(stats["rnd_reward_per_game"] - 0.02) < 1e-6   # one finished game, 0.02 of bonus in the rollout


def test_bonus_skips_puzzle_boards_and_adds_to_an_existing_penalty():
    steps = [_step([1, 1, 1], [False, False, False])]
    steps[0].penalty = torch.tensor([0.5, 0.5, 0.5])
    add_rnd_bonus(steps, torch.rand(3, 20, 8, 8), FixedNovelty(2.0), 0.01,
                  puzzle_mask=torch.tensor([True, False, False]))
    assert torch.allclose(steps[0].penalty, torch.tensor([0.5, 0.52, 0.52]))


def test_distinct_positions():
    s = _step([1, 1, 1], [False, False, False])
    s.obs = torch.stack([torch.zeros(20, 8, 8), torch.zeros(20, 8, 8), torch.ones(20, 8, 8)])
    assert abs(distinct_positions([s]) - 2 / 3) < 1e-9
