import torch
from src.entrypoints.train import run_training_from_config


def test_training_smoke_runs_short_job_without_nan():
    config = {
        "num_envs": 2,
        "max_updates": 12,
        "steps_per_update": 3,
        "seed": 42,
        "env_type": "sync",
        "terminal_rewards": {"win": 2.0, "loss": -2.0, "draw": -0.5},
    }
    result = run_training_from_config(config)

    assert result is not None
    assert "logs" in result
    assert "losses" in result
    assert len(result["losses"]) > 0, "No losses recorded"

    for loss in result["losses"]:
        assert not torch.isnan(torch.tensor(loss)), "Loss is NaN"


PUZZLE_ROWS = """puzzle_id,fen,mating_moves,rating
p1,6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1,a1a8,600
p2,7k/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1,a1a8,600
p3,r5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1,a8a1,600
"""


def test_training_smoke_with_puzzle_curriculum_and_eval(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text(PUZZLE_ROWS)
    config = {
        "num_envs": 2,
        "max_updates": 2,
        "steps_per_update": 2,
        "seed": 1,
        "env_type": "sync",
        "puzzle_fraction": 0.5,
        "puzzle_train_file": str(path),
        "puzzle_eval_file": str(path),
        "eval_interval": 1,
        "log_interval": 1,
    }
    result = run_training_from_config(config)
    logs = result["logs"]
    assert [e["episode"] for e in logs] == [1, 2]
    assert logs[-1]["puzzle_attempts"] >= 1  # one puzzle board, one attempt per ply
    for entry in logs:
        assert entry["puzzle_count"] == 3
        assert 0.0 <= entry["puzzle_top1"] <= 1.0
        assert 0.0 <= entry["puzzle_mate_prob"] <= 1.0


def test_training_smoke_ppo_logs_diagnostics():
    config = {
        "num_envs": 2, "max_updates": 3, "steps_per_update": 3, "seed": 3, "env_type": "sync",
        "algorithm": "ppo", "ppo_epochs": 2, "ppo_minibatches": 2, "log_interval": 1,
    }
    result = run_training_from_config(config)
    for loss in result["losses"]:
        assert not torch.isnan(torch.tensor(loss))
    for entry in result["logs"]:
        assert isinstance(entry["mean_clip_fraction"], float)
        assert isinstance(entry["mean_approx_kl"], float)
        assert isinstance(entry["mean_value_loss"], float)


def test_training_smoke_a2c_has_null_clip_fraction():
    result = run_training_from_config({"num_envs": 2, "max_updates": 1, "steps_per_update": 2, "log_interval": 1})
    assert result["logs"][-1]["mean_clip_fraction"] is None
    assert isinstance(result["logs"][-1]["mean_approx_kl"], float)


def test_continuation_restores_optimizer_state_when_present(tmp_path, capsys):
    from src.model.chess_model import ChessPolicyProbs
    from src.model.checkpoints import save_model
    m = ChessPolicyProbs(num_filters=8, num_blocks=1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    (sum(p.sum() for p in m.parameters())).backward(); opt.step()          # one real Adam step
    save_model(m, tmp_path, updates=1)
    torch.save(opt.state_dict(), tmp_path / "optimizer.pth")
    config = {"num_envs": 2, "max_updates": 1, "steps_per_update": 2, "seed": 3, "env_type": "sync",
              "init_from": str(tmp_path), "device": "cpu",
              "terminal_rewards": {"win": 2.0, "loss": -2.0, "draw": -0.5}}
    result = run_training_from_config(config)
    assert "optimizer state restored" in capsys.readouterr().out
    steps = [st["step"] for st in result["optimizer"].state_dict()["state"].values()]
    assert steps and min(float(s) for s in steps) >= 2          # the saved step (1) plus this run's
    config["resume_optimizer"] = False
    result2 = run_training_from_config(config)
    steps2 = [float(st["step"]) for st in result2["optimizer"].state_dict()["state"].values()]
    assert max(steps2) == 1


def test_training_smoke_reply_aux_logs_and_resumes_optimizer(tmp_path, capsys):
    """Change opponent-reply-aux: the head is added to a checkpoint without one, the saved one-group Adam state still
    restores, the reply head trains in its own group, and the three reply fields are logged."""
    base = {"num_envs": 2, "steps_per_update": 3, "seed": 5, "env_type": "sync", "algorithm": "ppo",
            "ppo_epochs": 1, "ppo_minibatches": 1, "log_interval": 1, "num_filters": 8, "num_blocks": 1}
    first = run_training_from_config({**base, "max_updates": 1})
    torch.save(first["model"].state_dict(), tmp_path / "model_1_episodes_1.pth")
    torch.save(first["optimizer"].state_dict(), tmp_path / "optimizer.pth")
    result = run_training_from_config({**base, "max_updates": 2, "init_from": str(tmp_path), "reply_aux_coef": 0.15})
    assert "optimizer state restored" in capsys.readouterr().out
    model, opt = result["model"], result["optimizer"]
    assert hasattr(model, "reply_head") and len(opt.param_groups) == 2
    assert model.reply_head[4].weight.abs().sum().item() > 0
    entry = result["logs"][-1]
    assert isinstance(entry["reply_ce"], float) and isinstance(entry["reply_top1"], float)
    assert isinstance(entry["reply_grad_ratio"], float)


def test_training_smoke_mmd_logs_magnet_kl():
    """Change mmd-magnet: the magnet KL is logged and grows from 0 as the learner moves away from its start."""
    result = run_training_from_config({"num_envs": 2, "steps_per_update": 3, "seed": 6, "env_type": "sync",
                                       "algorithm": "ppo", "ppo_epochs": 1, "ppo_minibatches": 1, "log_interval": 1,
                                       "num_filters": 8, "num_blocks": 1, "max_updates": 3, "mmd_alpha": 0.05})
    kls = [e["magnet_kl"] for e in result["logs"]]
    assert all(isinstance(k, float) and k >= 0 for k in kls)
    assert kls[0] < 1e-6 < kls[-1]


def test_training_smoke_groupnorm_network():
    """Change groupnorm-prior: a network built with norm group trains end to end without NaNs."""
    result = run_training_from_config({"num_envs": 2, "steps_per_update": 3, "seed": 7, "env_type": "sync",
                                       "algorithm": "ppo", "ppo_epochs": 1, "ppo_minibatches": 1, "log_interval": 1,
                                       "num_filters": 32, "num_blocks": 1, "max_updates": 2, "norm": "group"})
    assert result["model"].norm == "group"
    for loss in result["losses"]:
        assert not torch.isnan(torch.tensor(loss))
