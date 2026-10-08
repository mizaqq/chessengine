"""V-trace for one side's own plies (change vtrace-replay): the spec scenarios, and equality with GAE on-policy."""
import torch
from torch.testing import assert_close

from src.core.types import StepRecord
from src.model.returns import compute_gae_for_model, compute_vtrace_for_model

WHITE, BLACK = 1, 0


def _step(player, value=0.0, done=False, tr_w=0.0, tr_b=0.0, n=1):
    return StepRecord(
        player=torch.tensor([player] * n, dtype=torch.long), obs=torch.zeros(n, 20, 8, 8),
        legal_mask=torch.ones(n, 4674), action=torch.zeros(n, dtype=torch.long), old_log_prob=torch.zeros(n),
        old_value=torch.tensor([value] * n, dtype=torch.float32), entropy=torch.zeros(n),
        num_legal=torch.ones(n) * 20, potential_white=torch.zeros(n), done=torch.tensor([done] * n),
        terminal_r_white=torch.tensor([tr_w] * n), terminal_r_black=torch.tensor([tr_b] * n),
    )


def _game():
    """White plies at 0 and 2 with V = 0.2 and 0.1; Black's ply between; White wins after ply 2 (+2)."""
    return [_step(WHITE, 0.2), _step(BLACK, -0.3), _step(WHITE, 0.1, done=True, tr_w=2.0, tr_b=-2.0)]


def _vtrace(steps, ratios, rho_bar=1.0, c_bar=1.0):
    values = [s.old_value for s in steps]
    log_ratio = [torch.log(torch.tensor([r])) for r in ratios]
    return compute_vtrace_for_model(steps, WHITE, torch.zeros(1), gamma=0.99, lam=0.95, final_material=torch.zeros(1),
                                    values=values, log_ratio=log_ratio, rho_bar=rho_bar, c_bar=c_bar,
                                    shaping_scale=0.0)


def test_on_policy_equals_gae():
    steps = _game()
    adv, tgt, rho = _vtrace(steps, [1.0, 1.0, 1.0])
    g_adv, g_tgt = compute_gae_for_model(steps, WHITE, torch.zeros(1), 0.99, 0.95, torch.zeros(1), shaping_scale=0.0)
    assert_close(adv[0], torch.tensor([1.667]), atol=1e-3, rtol=0); assert_close(adv[2], torch.tensor([1.88]))
    assert_close(tgt[0], torch.tensor([1.867]), atol=1e-3, rtol=0); assert_close(tgt[2], torch.tensor([1.98]))
    for i in (0, 2):
        assert_close(adv[i], g_adv[i]); assert_close(tgt[i], g_tgt[i])
    assert adv[1].item() == 0 and rho[1].item() == 0          # Black's ply is not White's


def test_disliked_move_is_down_weighted():
    adv, tgt, rho = _vtrace(_game(), [1.0, 1.0, 0.25])
    assert_close(rho[2], torch.tensor([0.25]))
    assert_close(tgt[2], torch.tensor([0.57]), atol=1e-4, rtol=0)
    assert_close(tgt[0], torch.tensor([0.541]), atol=1e-3, rtol=0)
    assert_close(adv[0], torch.tensor([0.341]), atol=1e-3, rtol=0)
    assert_close(adv[2], torch.tensor([1.88]), atol=1e-4, rtol=0)


def test_ratios_are_capped():
    _, _, rho = _vtrace(_game(), [3.0, 1.0, 3.0])
    assert_close(rho[0], torch.tensor([1.0])); assert_close(rho[2], torch.tensor([1.0]))
    # c = lam * min(1, 3) = lam: the targets equal the on-policy ones
    _, tgt_capped, _ = _vtrace(_game(), [3.0, 1.0, 3.0])
    _, tgt_on, _ = _vtrace(_game(), [1.0, 1.0, 1.0])
    assert_close(tgt_capped[0], tgt_on[0])


def test_random_multiboard_rollout_on_policy_matches_gae():
    torch.manual_seed(0)
    n, T = 6, 30
    steps = []
    for t in range(T):
        done = torch.rand(n) < 0.1
        s = _step(WHITE if t % 2 == 0 else BLACK, n=n)
        s.old_value = torch.randn(n) * 0.5
        s.potential_white = torch.randn(n)
        s.done = done
        s.terminal_r_white = torch.where(done, torch.randn(n), torch.zeros(n))
        s.terminal_r_black = -s.terminal_r_white
        steps.append(s)
    boot, mat = torch.randn(n), torch.randn(n)
    for mid in (WHITE, BLACK):
        g_adv, g_tgt = compute_gae_for_model(steps, mid, boot, 0.99, 0.95, mat, shaping_scale=0.5)
        v_adv, v_tgt, _ = compute_vtrace_for_model(steps, mid, boot, 0.99, 0.95, mat,
                                                   values=[s.old_value for s in steps],
                                                   log_ratio=[torch.zeros(n) for _ in steps], shaping_scale=0.5)
        for a, b in zip(g_adv, v_adv):
            assert_close(a, b)
        for a, b in zip(g_tgt, v_tgt):
            assert_close(a, b)


def test_stale_sample_loss_is_weighted():
    from src.model.training import ppo_policy_loss
    loss, ratio = ppo_policy_loss(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([2.0]), 0.2,
                                  weight=torch.tensor([0.5]))
    assert_close(loss, torch.tensor(-1.0)); assert_close(ratio, torch.tensor([1.0]))


def test_no_weight_is_todays_surrogate():
    from src.model.training import ppo_policy_loss
    a = ppo_policy_loss(torch.tensor([0.1, -0.3]), torch.tensor([0.0, 0.0]), torch.tensor([1.0, -2.0]), 0.2)[0]
    b = ppo_policy_loss(torch.tensor([0.1, -0.3]), torch.tensor([0.0, 0.0]), torch.tensor([1.0, -2.0]), 0.2,
                        weight=torch.ones(2))[0]
    assert_close(a, b)
