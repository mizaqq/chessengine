from torch import nn
import torch
from torch.distributions.utils import logits_to_probs
import torch.nn as nn
import torch.nn.functional as F


def make_norm(channels, norm="batch"):
    """BatchNorm (default) or GroupNorm with min(32, channels) groups (change groupnorm-prior; Wu & He 2018).
    GroupNorm normalises within each position, so an output never depends on the rest of the batch, and train and
    eval mode are the same."""
    if norm == "group":
        return nn.GroupNorm(min(32, channels), channels)
    if norm != "batch":
        raise ValueError(f"norm must be 'batch' or 'group', got {norm!r}")
    return nn.BatchNorm2d(channels)


class ResBlock(nn.Module):
    def __init__(self, num_filters, norm="batch"):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = make_norm(num_filters, norm)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = make_norm(num_filters, norm)

    def forward(self, x):
        residual = x  # Save the input
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # Add the input back (the "shortcut")
        return F.relu(out)


class ChessPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_input = nn.Sequential(
            nn.Conv2d(20, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.res_tower = nn.Sequential(*[ResBlock(64) for _ in range(2)])

        self.policy_head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1),  # 1x1 conv to reduce depth
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 4674),  # Map to action space
        )

    def forward(self, obs, mask=None):
        # obs shape: (Batch, 111, 8, 8)
        x = self.conv_input(obs)
        x = self.res_tower(x)
        logits = self.policy_head(x)

        if mask is not None:
            # Illegal move masking: Set logits of illegal moves to a very low value
            # mask shape: (Batch, 4674)
            logits = torch.where(
                mask.bool(), logits, torch.tensor(-1e9).to(logits.device)
            )

        return logits


class ChessPolicyProbs(nn.Module):
    def __init__(self, num_filters=128, num_blocks=10, value_bins=1, value_min=-2.2, value_max=2.2,
                 value_sigma_ratio=0.75, reply_head=False, norm="batch"):
        super().__init__()
        self.norm = norm
        self.num_filters, self.num_blocks = int(num_filters), int(num_blocks)
        # Value head output (change value-learning): 1 = scalar V (MSE); m > 1 = logits over m bins
        # on [value_min, value_max], V = expected bin centre, trained with HL-Gauss (src/model/value.py).
        self.value_bins = int(value_bins)
        self.value_min, self.value_max = float(value_min), float(value_max)
        self.value_sigma_ratio = float(value_sigma_ratio)
        self.conv_input = nn.Sequential(
            nn.Conv2d(20, num_filters, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.res_tower = nn.Sequential(*[ResBlock(num_filters, norm) for _ in range(num_blocks)])

        self.policy_head = nn.Sequential(
            nn.Conv2d(num_filters, 32, kernel_size=1),  # 1x1 conv to reduce depth
            make_norm(32, norm),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 4674),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(num_filters, 1, kernel_size=1),  # reduce to 1 channel
            make_norm(1, norm),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, self.value_bins),
        )
        if self.value_bins > 1:
            from src.model.value import bin_centres
            self.register_buffer("value_centres", bin_centres(self.value_bins, self.value_min, self.value_max),
                                 persistent=False)
            # Saved with the weights so a binned checkpoint reloads with its own range and smoothing.
            self.register_buffer("value_range", torch.tensor([self.value_min, self.value_max, self.value_sigma_ratio]))
        if reply_head:
            # Change opponent-reply-aux (KataGo, Wu 2019 §3.4): a separate head on the trunk that predicts the
            # opponent's next move from the current position; an auxiliary target, never used for play. It has its
            # own 1x1 conv rather than sharing the policy head's features: sharing them sharpened the policy at every
            # useful weight (smoke runs, 2026-10-13). The last layer is zero-initialised, so it starts uniform.
            self.reply_head = nn.Sequential(
                nn.Conv2d(num_filters, 32, kernel_size=1),
                make_norm(32, norm),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * 8 * 8, 4674),
            )
            nn.init.zeros_(self.reply_head[4].weight)
            nn.init.zeros_(self.reply_head[4].bias)

    def forward(self, obs, mask=None, detach_value=False, return_value_logits=False, return_reply_logits=False):
        """Runs on the device the weights live on and returns on the caller's device,
        so environments, rollouts and losses stay device-agnostic (src/model/device.py).

        `detach_value` (PPG policy phase): the value head reads a detached trunk, so the value
        loss trains the value head only. `return_value_logits`: also return the value head's raw
        output (the bin logits; the scalar itself for 1 bin). `return_reply_logits`: also return the reply
        head's raw logits, last (change opponent-reply-aux; needs a network built with `reply_head=True`)."""
        out_device = obs.device
        dev = self.conv_input[0].weight.device
        x = self.conv_input(obs.to(dev))
        x = self.res_tower(x)
        logits = self.policy_head(x)
        if mask is not None:
            logits = torch.where(mask.to(dev).bool(), logits, torch.tensor(-1e9, device=dev))
        probs = F.softmax(logits, dim=-1)
        v_out = self.value_head(x.detach() if detach_value else x)
        if self.value_bins > 1:
            value = (F.softmax(v_out, dim=-1) * self.value_centres).sum(-1, keepdim=True)
        else:
            value = v_out
        out = (probs.to(out_device), value.to(out_device))
        if return_value_logits:
            out = out + (v_out.to(out_device),)
        if return_reply_logits:
            out = out + (self.reply_head(x).to(out_device),)
        return out
