"""Rehearsal of the supervised human-move loss inside PPO (change rehearsal-ppo, 2026-09-22).

Every RL arm from the high-Elo prior lost human-move accuracy on held-out human positions
(0.481 -> 0.43 after 50 updates, ~0.37 by the alarm); KL anchors measured on the learner's own
positions did not stop it, because nothing pulled on the positions the prior was trained on.
InstructGPT's PPO-ptx (Ouyang et al. 2022, eq. 2) mixes the pretraining loss on pretraining data
into every PPO step for the same reason: "mixing in pretraining updates performs better than the
simpler solution of increasing the KL coefficient". Here the pretraining loss is the masked
cross-entropy to the human move (scripts/pretrain_human.py) on a random subset of the SL
training split (scripts/subset_npz.py); the evaluation split stays held out.
"""
import numpy as np
import torch

from scripts.prepare_games import unpack_mask, unpack_obs


class HumanPositions:
    """Packed human positions (.npz from prepare_games / subset_npz) with random minibatches."""

    def __init__(self, path, seed: int = 0, limit: int | None = None):
        d = np.load(path)
        n = d["action"].shape[0]
        keep = np.arange(n) if limit is None or limit >= n else np.sort(np.random.RandomState(seed).choice(n, limit, replace=False))
        self.obs, self.nop, self.mask = d["obs"][keep], d["nop"][keep], d["mask"][keep]
        self.action = d["action"][keep].astype(np.int64)
        self._rng = np.random.RandomState(seed + 1)

    def __len__(self):
        return self.action.shape[0]

    def rows(self, idx):
        return (unpack_obs(self.obs[idx], self.nop[idx]), unpack_mask(self.mask[idx]),
                torch.tensor(self.action[idx]))

    def sample(self, n: int):
        return self.rows(self._rng.randint(0, len(self), size=n))

    def fixed(self, n: int, seed: int = 0):
        """A fixed evaluation subset (same rows every call)."""
        idx = np.sort(np.random.RandomState(seed).choice(len(self), min(n, len(self)), replace=False))
        return self.rows(idx)


def human_ce(model, obs, mask, action):
    """Masked cross-entropy to the human move, the SL loss; also returns top-1 agreement."""
    device = next(model.parameters()).device
    probs, _ = model(obs.to(device), mask.to(device))
    action = action.to(probs.device)
    logp = torch.log(probs.gather(1, action[:, None]).squeeze(1) + 1e-8)
    return -logp.mean(), (probs.argmax(dim=1) == action).float().mean()
