"""Replay samplers for the RIQL-to-SAC online phase."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.distributions import Normal
from torch.nn import functional as F

from replay import sample_mixture


class LinearReplaySampler:
    """Linearly decrease the fraction of offline samples in each batch."""

    def __init__(self, offline, online, online_steps, rho0=.5):
        if online_steps <= 0 or not 0 <= rho0 <= 1:
            raise ValueError('online_steps must be positive and rho0 in [0, 1]')
        self.offline, self.online = offline, online
        self.online_steps, self.rho0 = int(online_steps), float(rho0)

    def ratio(self, step):
        if step < 0:
            raise ValueError('step cannot be negative')
        return self.rho0 * max(0., 1. - step / self.online_steps)

    def sample(self, batch_size, step, device='cpu'):
        return sample_mixture(self.offline, self.online, batch_size, self.ratio(step), device)


@torch.no_grad()
def sac_action_log_prob(agent, observations, actions, action_epsilon=1e-6):
    """Log density of the actual tanh-squashed SAC policy, for stored actions.

    Actions at or beyond the action-space boundary are clipped before atanh.
    """
    clipped = actions.clamp(-1. + action_epsilon, 1. - action_epsilon)
    raw = torch.atanh(clipped)
    mean = agent.actor.mean_linear(agent.actor.net(observations))
    log_std = agent.actor.log_std.clamp(-5, 2).expand_as(mean)
    normal = Normal(mean, log_std.exp())
    jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
    return (normal.log_prob(raw) - jacobian).sum(-1)


class ActorLikelihoodReplay:
    """Single-buffer, transition-level actor-likelihood priority sampler.

    At refresh, a CDF is built for all existing transitions. Transitions added
    afterwards have weight 1 until the next refresh. Sampling uses binary search
    on the CDF plus uniform draws from these new transitions.
    """

    def __init__(self, replay, offline_size, seed=0, temperature=5.,
                 clip=(-30., 10.), refresh_interval=1000, action_epsilon=1e-6,
                 score_batch_size=8192):
        if not 0 < offline_size <= len(replay):
            raise ValueError('offline_size must identify a nonempty replay prefix')
        if temperature <= 0 or clip[0] >= clip[1] or refresh_interval <= 0:
            raise ValueError('Invalid priority parameters')
        if not 0 < action_epsilon < 1 or score_batch_size < 1:
            raise ValueError('Invalid action epsilon or scoring batch size')
        self.replay, self.offline_size = replay, int(offline_size)
        self.rng = np.random.default_rng(seed)
        self.temperature, self.clip = float(temperature), tuple(map(float, clip))
        self.refresh_interval = int(refresh_interval)
        self.action_epsilon, self.score_batch_size = float(action_epsilon), int(score_batch_size)
        self.cdf = None
        self.scored_size = 0
        self.sum_weights_squared = 0.
        self.max_weight = 0.
        self.clipped_action_fraction = None
        self.sampled_offline_fraction = None

    def maybe_refresh(self, agent, step):
        """Refresh on the first update and at the configured env-step multiples."""
        if step < 1:
            raise ValueError('Online step must be positive')
        if self.cdf is None or step % self.refresh_interval == 0:
            self.refresh(agent)
            return True
        return False

    def add(self, transition):
        if len(self.replay) >= self.replay.capacity or self.replay.position != len(self.replay):
            raise ValueError('ActorLikelihoodReplay requires append-only capacity; overwriting invalidates priorities')
        self.replay.add(transition)

    @torch.no_grad()
    def refresh(self, agent):
        size = len(self.replay)
        weights = np.empty(size, dtype=np.float64)
        clipped_count = 0
        action_count = 0
        for start in range(0, size, self.score_batch_size):
            end = min(size, start + self.score_batch_size)
            states = torch.as_tensor(self.replay.data['observations'][start:end], device=agent.device)
            actions = torch.as_tensor(self.replay.data['actions'][start:end], device=agent.device)
            clipped_count += int(((actions <= -1. + self.action_epsilon) | (actions >= 1. - self.action_epsilon)).sum().item())
            action_count += actions.numel()
            scores = sac_action_log_prob(agent, states, actions, self.action_epsilon)
            if not torch.isfinite(scores).all():
                raise ValueError('Nonfinite actor log likelihood')
            weights[start:end] = torch.exp(scores.clamp(*self.clip) / self.temperature).cpu().numpy()
        self.cdf = np.cumsum(weights, dtype=np.float64)
        self.scored_size = size
        self.sum_weights_squared = float(np.dot(weights, weights))
        self.max_weight = float(weights.max())
        self.clipped_action_fraction = clipped_count / action_count

    def sample(self, batch_size, device='cpu'):
        if batch_size < 1 or self.cdf is None:
            raise ValueError('A positive batch size and initial priority refresh are required')
        if len(self.replay) < self.scored_size:
            raise ValueError('Replay was modified outside the priority sampler')
        pending = len(self.replay) - self.scored_size
        base_mass = self.cdf[-1]
        draws = self.rng.random(batch_size) * (base_mass + pending)
        base = draws < base_mass
        indices = np.empty(batch_size, dtype=np.int64)
        indices[base] = np.searchsorted(self.cdf, draws[base], side='right')
        if pending:
            indices[~base] = self.scored_size + np.floor(draws[~base] - base_mass).astype(np.int64)
        self.sampled_offline_fraction = float(np.mean(indices < self.offline_size))
        result = {key: torch.as_tensor(value[indices], device=device) for key, value in self.replay.data.items()}
        result['_offline'] = torch.as_tensor(indices < self.offline_size, dtype=torch.float32, device=device)
        return result

    def diagnostics(self):
        if self.cdf is None:
            return {}
        pending = len(self.replay) - self.scored_size
        mass = self.cdf[-1] + pending
        return {'priority_ess': float(mass * mass / (self.sum_weights_squared + pending)),
                'priority_max_probability': float(max(self.max_weight, 1. if pending else 0.) / mass),
                'priority_action_clipped_fraction': self.clipped_action_fraction,
                'sampled_offline_fraction': self.sampled_offline_fraction}
