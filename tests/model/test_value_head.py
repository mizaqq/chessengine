import pytest
import torch

from src.model.checkpoints import architecture_of, load_matching
from src.model.chess_model import ChessPolicyProbs
from src.model.value import hl_gauss_target, value_loss


def small(**kw):
    return ChessPolicyProbs(num_filters=8, num_blocks=2, **kw).eval()


def test_scalar_checkpoint_fills_binned_model_with_identical_policy():
    torch.manual_seed(0)
    scalar = small()
    binned = small(value_bins=51)
    fresh = load_matching(binned, scalar.state_dict())
    assert set(fresh) == {"value_head.6.weight", "value_head.6.bias", "value_range"}
    obs, mask = torch.randn(3, 20, 8, 8), torch.ones(3, 4674)
    with torch.no_grad():
        assert torch.allclose(scalar(obs, mask)[0], binned(obs, mask)[0])


def test_architecture_round_trip():
    assert "value_bins" not in architecture_of(small().state_dict())          # old checkpoints stay scalar
    arch = architecture_of(small(value_bins=51, value_min=-3.0, value_max=3.0).state_dict())
    assert arch["value_bins"] == 51 and arch["value_min"] == pytest.approx(-3.0) and arch["value_max"] == pytest.approx(3.0)
    m = ChessPolicyProbs(**arch)
    m.load_state_dict(small(value_bins=51, value_min=-3.0, value_max=3.0).state_dict())


def test_certain_bin_gives_its_centre():
    m = small(value_bins=51)
    width = 4.4 / 51
    centres = m.value_centres
    k = int(torch.argmin((centres - 1.0).abs()))
    with torch.no_grad():
        m.value_head[6].weight.zero_()
        m.value_head[6].bias.fill_(-50.0)
        m.value_head[6].bias[k] = 50.0
        _, v = m(torch.randn(2, 20, 8, 8), torch.ones(2, 4674))
    assert (v - 1.0).abs().max().item() <= width / 2 + 1e-6


def test_hl_gauss_target_on_a_centre():
    m, vmin, vmax = 51, -2.2, 2.2
    p = hl_gauss_target(torch.tensor([0.0]), m, vmin, vmax, 0.75)[0]
    c = m // 2
    assert torch.allclose(p, p.flip(0), atol=1e-6)                          # symmetric around the centre bin
    assert p[c].item() == pytest.approx(0.495, abs=0.005)
    assert p[c - 3:c + 4].sum().item() == pytest.approx(1.0, abs=1e-4)      # essentially within +-3 bins
    assert p.sum().item() == pytest.approx(1.0)


def test_targets_are_clipped_to_the_range():
    p = hl_gauss_target(torch.tensor([5.0]), 51, -2.2, 2.2, 0.75)[0]
    assert p[-1] == p.max() and p.sum().item() == pytest.approx(1.0)


def test_value_loss_mse_for_scalar_and_ce_for_bins():
    scalar = small()
    v = torch.tensor([[1.0], [0.0]])
    assert value_loss(v, v, torch.tensor([0.0, 0.0]), scalar).item() == pytest.approx(0.5)
    binned = small(value_bins=51)
    target = torch.tensor([0.3])
    good = torch.log(hl_gauss_target(target, 51, -2.2, 2.2, 0.75) + 1e-9)
    bad = torch.zeros(1, 51)
    assert value_loss(None, good, target, binned) < value_loss(None, bad, target, binned)


def test_explained_variance_perfect_and_useless():
    from src.model.training import explained_variance
    target = torch.tensor([2.0, -2.0, 0.0, 0.0])
    assert explained_variance(target, target.clone()) == pytest.approx(1.0)
    assert explained_variance(target, torch.zeros(4)) == pytest.approx(0.0)


def test_warm_start_tracks_the_scalar_value():
    from src.model.checkpoints import map_scalar_value_head
    torch.manual_seed(3)
    scalar = small()
    with torch.no_grad():                                   # make the scalar head output a spread of values
        scalar.value_head[6].weight.mul_(20.0)
    binned = small(value_bins=51)
    load_matching(binned, scalar.state_dict())
    map_scalar_value_head(binned, scalar.state_dict())
    obs, mask = torch.randn(64, 20, 8, 8), torch.ones(64, 4674)
    with torch.no_grad():
        v_old = scalar(obs, mask)[1].squeeze(-1)
        v_new = binned(obs, mask)[1].squeeze(-1)
    small_v = v_old.abs() < 0.5
    assert small_v.sum() >= 5
    assert (v_new[small_v] - v_old[small_v]).abs().max() < 0.05
    order = torch.argsort(v_old)                            # the mapping keeps the ranking of positions
    assert (v_new[order].diff() >= -1e-6).all()
