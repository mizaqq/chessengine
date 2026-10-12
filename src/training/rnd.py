"""Random Network Distillation novelty bonus (change rnd-exploration; Burda et al. 2018).

A frozen, randomly initialised target CNN maps a standardised position to 64 numbers; a predictor CNN learns to
reproduce them on positions the learner has visited. The squared prediction error is high for positions unlike the
ones trained on, and it is the novelty. Positions are whitened by a running mean/std and clipped to [-5, 5] (RND
networks only); novelty is divided by a running std of per-board discounted novelty sums (gamma_I 0.99), as in the
paper's code.

`add_rnd_bonus` turns novelty into a per-move reward: each learner move on a non-puzzle board gains
coef * novelty(position it created); a game-ending move gains 0. The bonus is added to `StepRecord.penalty`, the
per-ply reward term GAE already adds to the shaped reward.
"""
import torch
from torch import nn


class RunningMeanStd:
    """Running mean and variance over batches (parallel-variance update)."""

    def __init__(self, shape=()):
        self.mean = torch.zeros(shape)
        self.var = torch.ones(shape)
        self.count = 1e-4

    def update(self, x):
        x = x.detach().float().cpu()
        b_mean, b_var, b_count = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        total = self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta.pow(2) * self.count * b_count / total
        self.var = m2 / total
        self.count = total


def _cnn(extra_head: bool):
    layers = [nn.Conv2d(20, 32, 3, padding=1), nn.LeakyReLU(),
              nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.LeakyReLU(),
              nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.LeakyReLU(), nn.Flatten()]
    if extra_head:                          # the predictor is a little deeper than the target (paper's code)
        layers += [nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 64)]
    else:
        layers += [nn.Linear(256, 64)]
    return nn.Sequential(*layers)


class RND:
    def __init__(self, lr=1e-4, gamma_i=0.99, device="cpu", seed=0):
        with torch.random.fork_rng(devices=[]):       # own seed, without disturbing the training RNG
            torch.manual_seed(seed)
            self.target = _cnn(False).to(device)
            self.predictor = _cnn(True).to(device)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.obs_rms = RunningMeanStd((20, 8, 8))
        self.ret_rms = RunningMeanStd(())
        self.gamma_i = gamma_i
        self.device = device
        self.returns = None                 # per-board discounted novelty sum (non-episodic)

    def _norm(self, obs):
        mean, std = self.obs_rms.mean.to(obs.device), self.obs_rms.var.sqrt().to(obs.device)
        return ((obs - mean) / (std + 1e-8)).clamp(-5, 5)

    def raw_error(self, obs):
        x = self._norm(obs.to(self.device))
        with torch.no_grad():
            t = self.target(x)
            p = self.predictor(x)
        return (p - t).pow(2).mean(-1).cpu()

    def novelty(self, obs_tn):
        """[T, N, 20, 8, 8] -> normalised novelty [T, N]; updates the observation and return statistics."""
        T, N = obs_tn.shape[:2]
        flat = obs_tn.reshape(T * N, *obs_tn.shape[2:])
        self.obs_rms.update(flat)
        err = torch.cat([self.raw_error(flat[i:i + 2048]) for i in range(0, T * N, 2048)]).reshape(T, N)
        if self.returns is None or self.returns.shape[0] != N:
            self.returns = torch.zeros(N)
        rets = []
        for t in range(T):
            self.returns = self.returns * self.gamma_i + err[t]
            rets.append(self.returns.clone())
        self.ret_rms.update(torch.stack(rets).reshape(-1))
        return err / (self.ret_rms.var.sqrt() + 1e-8)

    def train(self, obs, batch=256):
        """One pass over `obs` (a sample of learner positions); returns the mean loss."""
        if obs.shape[0] == 0:
            return None
        perm = torch.randperm(obs.shape[0])
        total, n = 0.0, 0
        for i in range(0, obs.shape[0], batch):
            x = self._norm(obs[perm[i:i + batch]].to(self.device))
            loss = (self.predictor(x) - self.target(x)).pow(2).mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            total += loss.item(); n += 1
        return total / n


def learner_rows(step):
    return step.learner if step.learner is not None else torch.ones_like(step.done, dtype=torch.bool)


def add_rnd_bonus(steps, final_obs, rnd, coef, puzzle_mask, train_fraction=0.25, generator=None):
    """Add coef * novelty(next position) to each learner move's `penalty`; train the predictor on a random
    `train_fraction` of the learner positions. Returns stats."""
    T, N = len(steps), steps[0].obs.shape[0]
    next_obs = torch.stack([steps[t + 1].obs for t in range(T - 1)] + [final_obs])
    nov = rnd.novelty(next_obs)
    eligible = torch.stack([learner_rows(s) & ~s.done & ~puzzle_mask for s in steps])
    bonus = torch.where(eligible, coef * nov, torch.zeros_like(nov))
    for t, s in enumerate(steps):
        s.penalty = bonus[t] if s.penalty is None else s.penalty + bonus[t]
    pos = next_obs[eligible]
    k = int(round(train_fraction * pos.shape[0]))
    idx = torch.randperm(pos.shape[0], generator=generator)[:k]
    loss = rnd.train(pos[idx]) if k > 0 else None
    games = int(sum(int(s.done[~puzzle_mask].sum()) for s in steps))
    return {"rnd_bonus_mean": float(nov[eligible].mean()) if eligible.any() else None,
            "rnd_reward_per_game": float(bonus.sum()) / games if games else None,
            "rnd_loss": loss}


def distinct_positions(steps):
    """Distinct learner positions / learner positions in a rollout."""
    obs = torch.cat([s.obs[learner_rows(s)] for s in steps])
    if obs.shape[0] == 0:
        return None
    return torch.unique(obs.reshape(obs.shape[0], -1), dim=0).shape[0] / obs.shape[0]
