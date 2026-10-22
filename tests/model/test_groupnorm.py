"""GroupNorm variant (change groupnorm-prior): the spec scenarios."""
import torch

from src.model.checkpoints import architecture_of, load_matching
from src.model.chess_model import ChessPolicyProbs


def _net(norm):
    torch.manual_seed(0)
    return ChessPolicyProbs(num_filters=64, num_blocks=2, norm=norm)


def test_output_independent_of_the_batch_in_both_modes():
    m = _net("group")
    x = torch.rand(1, 20, 8, 8)
    batch = torch.cat([x, torch.rand(63, 20, 8, 8)])
    mask = torch.ones(64, 4674)
    outs = []
    for mode in ("train", "eval"):
        getattr(m, mode)()
        with torch.no_grad():
            outs.append(m(x, mask[:1]))
            p, v = m(batch, mask)
            outs.append((p[:1], v[:1]))
    for p, v in outs[1:]:
        torch.testing.assert_close(p, outs[0][0], atol=1e-5, rtol=0)
        torch.testing.assert_close(v, outs[0][1], atol=1e-5, rtol=0)


def test_batchnorm_in_train_mode_does_depend_on_the_batch():
    m = _net("batch"); m.train()
    x = torch.rand(1, 20, 8, 8)
    with torch.no_grad():
        p1, _ = m(torch.cat([x, torch.rand(7, 20, 8, 8)]), torch.ones(8, 4674))
        p2, _ = m(torch.cat([x, torch.rand(7, 20, 8, 8) * 3]), torch.ones(8, 4674))
    assert (p1[0] - p2[0]).abs().max() > 1e-4


def test_old_checkpoint_rebuilt_with_batchnorm_unchanged():
    old = _net("batch"); old.eval()
    sd = old.state_dict()
    arch = architecture_of(sd)
    assert "norm" not in arch
    new = ChessPolicyProbs(**arch); new.load_state_dict(sd); new.eval()
    x, mask = torch.rand(4, 20, 8, 8), torch.ones(4, 4674)
    with torch.no_grad():
        torch.testing.assert_close(new(x, mask)[0], old(x, mask)[0])


def test_group_checkpoint_detected_and_loads_strict():
    sd = _net("group").state_dict()
    arch = architecture_of(sd)
    assert arch["norm"] == "group"
    ChessPolicyProbs(**arch).load_state_dict(sd)          # strict: every key matches


def test_group_counts():
    m = _net("group")
    assert m.value_head[1].num_groups == 1 and m.policy_head[1].num_groups == 32
    assert m.res_tower[0].bn1.num_groups == 32
    with_head = ChessPolicyProbs(num_filters=64, num_blocks=1, norm="group", reply_head=True)
    assert isinstance(with_head.reply_head[1], torch.nn.GroupNorm)
