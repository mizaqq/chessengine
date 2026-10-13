"""Opponent-reply auxiliary head (change opponent-reply-aux): the spec scenarios."""
import math

import torch

from src.core.types import StepRecord
from src.model.checkpoints import architecture_of, load_matching
from src.model.chess_model import ChessPolicyProbs
from src.model.training import _concat_batches, _gather_side, reply_targets, update_model

WHITE, BLACK = 1, 0


def _net(**kw):
    torch.manual_seed(0)
    m = ChessPolicyProbs(num_filters=8, num_blocks=1, **kw)
    m.eval()
    return m


def _mask(n_legal, n=1):
    m = torch.zeros(n, 4674)
    m[:, :n_legal] = 1
    return m


# --- network ---------------------------------------------------------------------------------------------------

def test_fresh_head_is_uniform_and_leaves_policy_and_value_unchanged():
    base = _net()
    with_head = _net(reply_head=True)
    load_matching(with_head, base.state_dict())
    obs, mask = torch.rand(3, 20, 8, 8), _mask(20, 3)
    p0, v0 = base(obs, mask)
    p1, v1, reply = with_head(obs, mask, return_reply_logits=True)
    torch.testing.assert_close(p0, p1); torch.testing.assert_close(v0, v1)
    masked = torch.where(mask.bool(), reply, torch.tensor(-1e9))
    torch.testing.assert_close(torch.softmax(masked, -1)[:, :20], torch.full((3, 20), 0.05))


def test_old_checkpoint_loads_with_zero_head():
    old = _net().state_dict()
    m = _net(reply_head=True)
    fresh = load_matching(m, old)
    assert fresh and all(k.startswith("reply_head.") for k in fresh)
    assert m.reply_head[4].weight.abs().sum().item() == 0
    for k, v in old.items():
        torch.testing.assert_close(m.state_dict()[k], v)


def test_checkpoint_with_head_loads_without_it_and_architecture_is_read():
    sd = _net(reply_head=True).state_dict()
    assert architecture_of(sd).get("reply_head") is True
    assert "reply_head" not in architecture_of(_net().state_dict())
    m = _net()
    load_matching(m, sd)                          # the head is ignored
    assert not hasattr(m, "reply_head")


# --- targets ---------------------------------------------------------------------------------------------------

def _step(player, action, done=False, n_legal=20):
    return StepRecord(
        player=torch.tensor([player]), obs=torch.rand(1, 20, 8, 8), legal_mask=_mask(n_legal),
        action=torch.tensor([action]), old_log_prob=torch.zeros(1), old_value=torch.zeros(1), entropy=torch.zeros(1),
        num_legal=torch.tensor([float(n_legal)]), potential_white=torch.zeros(1), done=torch.tensor([done]),
        terminal_r_white=torch.zeros(1), terminal_r_black=torch.zeros(1),
    )


def _gather(steps):
    zeros = [torch.zeros(1)] * len(steps)
    extra = reply_targets(steps)
    return _concat_batches([_gather_side(steps, zeros, zeros, WHITE, extra=extra),
                            _gather_side(steps, zeros, zeros, BLACK, extra=extra)])


def test_which_plies_get_a_target():
    # learner = White at steps 0 and 2; Black (opponent) plays action 7 at step 1 with 12 legal moves
    steps = [_step(WHITE, 3), _step(BLACK, 7, n_legal=12), _step(WHITE, 5)]
    steps[1] = StepRecord(**{**steps[1].__dict__, "learner": torch.tensor([False])})
    b = _gather(steps)
    assert b["obs"].shape[0] == 2                         # White's two plies
    assert b["reply_valid"].tolist() == [True, False]     # step 2 has no step 3 in the rollout
    assert b["reply_action"][0].item() == 7
    assert b["reply_mask"][0].sum().item() == 12          # step 1's legal mask


def test_game_end_has_no_target():
    steps = [_step(WHITE, 3, done=True), _step(WHITE, 4), _step(BLACK, 9)]
    extra = reply_targets(steps)
    assert extra["reply_valid"][0].item() is False
    assert extra["reply_valid"][1].item() is True and extra["reply_action"][1].item() == 9


# --- loss ------------------------------------------------------------------------------------------------------

def _batch(n=4, n_legal=20):
    return {"obs": torch.rand(n, 20, 8, 8), "legal_mask": _mask(n_legal, n), "action": torch.zeros(n, dtype=torch.long),
            "old_log_prob": torch.full((n,), -math.log(n_legal)), "old_value": torch.zeros(n), "adv": torch.zeros(n),
            "target": torch.zeros(n), "num_legal": torch.full((n,), float(n_legal)),
            "noisy": torch.zeros(n, dtype=torch.bool),
            "reply_action": torch.zeros(n, dtype=torch.long), "reply_mask": _mask(n_legal, n).bool(),
            "reply_valid": torch.ones(n, dtype=torch.bool)}


def test_fresh_head_loss_is_coef_times_log_legal():
    m = _net(reply_head=True)
    out = update_model(m, torch.optim.SGD(m.parameters(), lr=0.0), _batch(), reply_aux_coef=0.15)
    assert abs(out["reply_ce"] - math.log(20)) < 1e-4
    assert abs(0.15 * out["reply_ce"] - 0.449) < 1e-3
    assert out["reply_top1"] is not None and out["reply_grad_ratio"] is not None


def test_coef_zero_leaves_the_update_unchanged():
    b = _batch()
    runs = []
    for coef in (0.0, None):
        m = _net(reply_head=True)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        kw = {} if coef is None else {"reply_aux_coef": coef}
        out = update_model(m, opt, dict(b), **kw)
        runs.append((out, {k: v.clone() for k, v in m.state_dict().items()}))
    (o0, s0), (o1, s1) = runs
    assert o0["reply_ce"] is None and o1["reply_ce"] is None
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k
