"""PPG single-network phases and the value warm-up (change value-learning)."""
import pytest
import torch

from src.envs.open_spiel_vector_env import OpenSpielVectorEnv
from src.model.chess_model import ChessPolicyProbs
from src.model.training import run_chess_training, PPO_PRESET, update_model
from src.model.value import value_loss
from src.training.metrics import MetricsAggregator
from src.training.ppg import PPGBuffer, aux_phase


def small(**kw):
    torch.manual_seed(0)
    return ChessPolicyProbs(num_filters=8, num_blocks=2, **kw).eval()


def batch(n=32, target=2.0):
    torch.manual_seed(1)
    return {"obs": torch.randn(n, 20, 8, 8), "legal_mask": torch.ones(n, 4674), "target": torch.full((n,), target)}


def test_detached_value_loss_reaches_only_the_value_head():
    m = small()
    b = batch()
    probs, value, logits = m(b["obs"], b["legal_mask"], detach_value=True, return_value_logits=True)
    value_loss(value, logits, b["target"], m).backward()
    trunk = [p for n, p in m.named_parameters() if n.startswith(("conv_input", "res_tower", "policy_head"))]
    head = [p for n, p in m.named_parameters() if n.startswith("value_head")]
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in trunk)
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in head)


def test_aux_phase_raises_value_and_holds_the_policy():
    m = small()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    buf = PPGBuffer()
    buf.add(batch())
    b = batch()
    with torch.no_grad():
        p0, v0 = m(b["obs"], b["legal_mask"])
    stats = aux_phase(m, opt, buf, epochs=6, minibatches=4, beta_clone=1.0)
    with torch.no_grad():
        p1, v1 = m(b["obs"], b["legal_mask"])
    assert v1.mean() > v0.mean() + 0.1
    assert stats["ppg_policy_kl"] < 0.01


def _run(**kw):
    torch.manual_seed(0)
    env = OpenSpielVectorEnv(2)
    model = ChessPolicyProbs(num_filters=8, num_blocks=2, **kw.pop("model_kw", {}))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    logs, _, model, _ = run_chess_training(env, model, None, opt, None, metrics=MetricsAggregator(), steps=4,
                                           algorithm={**PPO_PRESET, "epochs": 1, "minibatches": 1},
                                           log_interval=1, **kw)
    return logs, model


def test_phase_timing():
    logs, _ = _run(episodes=10, ppg={"interval": 4, "aux_epochs": 1, "aux_minibatches": 1, "beta_clone": 1.0})
    phases = [x["ppg_phases"] for x in logs if "ppg_phases" in x]
    assert phases == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]                 # after updates 4 and 8, not 10
    assert "mean_value_explained_variance" in logs[-1]


def test_warmup_leaves_the_policy_alone():
    torch.manual_seed(5)
    obs, mask = torch.randn(4, 20, 8, 8), torch.ones(4, 4674)
    logs, model = _run(episodes=3, value_warmup_updates=3, model_kw={"value_bins": 51})
    with torch.no_grad():
        p_after, _ = model.eval()(obs, mask)
    torch.manual_seed(0)                                            # the same initial weights as _run's model
    fresh = ChessPolicyProbs(num_filters=8, num_blocks=2, value_bins=51).eval()
    with torch.no_grad():
        p_fresh, _ = fresh(obs, mask)
    assert torch.allclose(p_after, p_fresh)                         # identical policy after 3 warm-up updates
    assert logs[-1]["mean_value_loss"] is not None
