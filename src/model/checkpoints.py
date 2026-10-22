"""Save and load checkpoints in both layouts.

Shared network (2026-09-16 on): one file `model_<ts>_episodes_<N>.pth`, used for
both colours with observations oriented to the mover. Legacy: a
`white_model_*.pth` / `black_model_*.pth` pair, each used unoriented for its colour.
"""
import glob
from datetime import datetime
from pathlib import Path
from typing import Tuple

import torch

from src.model.chess_model import ChessPolicyProbs


def _stamp(timestamp=None) -> str:
    return timestamp or datetime.now().strftime("%Y%m%d%H%M%S")


def save_model(model, save_dir, updates: int, timestamp: str = None) -> Path:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"model_{_stamp(timestamp)}_episodes_{updates}.pth"
    torch.save(model.state_dict(), path)
    return path


def save_models(white_model, black_model, save_dir, updates: int, timestamp: str = None):
    """Legacy pair: <color>_model_<timestamp>_episodes_<updates>.pth."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ts = _stamp(timestamp)
    paths = []
    for name, model in (("white", white_model), ("black", black_model)):
        path = save_dir / f"{name}_model_{ts}_episodes_{updates}.pth"
        torch.save(model.state_dict(), path)
        paths.append(path)
    return paths


def architecture_of(state_dict) -> dict:
    """Width and depth of a saved network, read off its weights (conv_input.0.weight
    is [num_filters, 20, 3, 3]; res_tower.<i>.* keys count the blocks)."""
    num_filters = int(state_dict["conv_input.0.weight"].shape[0])
    blocks = {int(k.split(".")[1]) for k in state_dict if k.startswith("res_tower.")}
    out = {"num_filters": num_filters, "num_blocks": len(blocks)}
    bins = int(state_dict["value_head.6.weight"].shape[0]) if "value_head.6.weight" in state_dict else 1
    if bins > 1:
        out["value_bins"] = bins                  # HL-Gauss head (change value-learning)
        if "value_range" in state_dict:
            vmin, vmax, ratio = (float(x) for x in state_dict["value_range"])
            out.update(value_min=vmin, value_max=vmax, value_sigma_ratio=ratio)
    if "res_tower.0.bn1.weight" in state_dict and "res_tower.0.bn1.running_mean" not in state_dict:
        out["norm"] = "group"                     # GroupNorm saves no running statistics (change groupnorm-prior)
    if any(k.startswith("reply_head.") for k in state_dict):
        out["reply_head"] = True                  # opponent-reply head (change opponent-reply-aux)
    return out


def map_scalar_value_head(model, scalar_state) -> None:
    """Warm-start a binned value head from a scalar one (change value-learning, owner's option 1).

    The scalar head ends in V = w.h + b. Setting bin i's logit to k c_i (w.h + b), with c_i the bin
    centre and k = 1 / mean(c^2), gives p_i proportional to exp(k c_i V): a distribution whose mean
    tracks V (0.5 -> 0.49, 1.5 -> 1.2 on 51 bins over [-2.2, 2.2]), exactly representable in the new
    last layer. The warm-up then refines it instead of learning from a random head."""
    w = scalar_state["value_head.6.weight"]          # [1, 128]
    b = scalar_state["value_head.6.bias"]            # [1]
    c = model.value_centres.to(w.dtype).cpu()
    k = 1.0 / float((c * c).mean())
    with torch.no_grad():
        model.value_head[6].weight.copy_((k * c)[:, None] * w)
        model.value_head[6].bias.copy_(k * c * b)


def load_matching(model, state_dict) -> list:
    """Copy every tensor whose name and shape match; return the names left at their fresh init
    (a scalar-head checkpoint into a binned model leaves the value head's last layer)."""
    own = model.state_dict()
    fresh = [k for k in own if k not in state_dict or state_dict[k].shape != own[k].shape]
    model.load_state_dict({k: v for k, v in state_dict.items() if k in own and v.shape == own[k].shape}, strict=False)
    return fresh


def _load(path) -> ChessPolicyProbs:
    sd = torch.load(path, map_location="cpu")
    m = ChessPolicyProbs(**architecture_of(sd))
    m.load_state_dict(sd)
    return m


def load_models(ckpt_dir) -> Tuple[ChessPolicyProbs, ChessPolicyProbs, bool, dict]:
    """Return (white_model, black_model, oriented, paths) from the newest checkpoint(s).

    A single `model_*.pth` is returned twice with oriented=True; a legacy pair is
    returned as two models with oriented=False.
    """
    ckpt_dir = Path(ckpt_dir)
    shared = sorted(glob.glob(str(ckpt_dir / "model_*.pth")))
    if shared:
        m = _load(shared[-1])
        return m, m, True, {"model": shared[-1]}
    white = sorted(glob.glob(str(ckpt_dir / "white_model_*.pth")))
    black = sorted(glob.glob(str(ckpt_dir / "black_model_*.pth")))
    if not white or not black:
        raise FileNotFoundError(f"no model_*.pth or white/black pair in {ckpt_dir}")
    return _load(white[-1]), _load(black[-1]), False, {"white": white[-1], "black": black[-1]}
