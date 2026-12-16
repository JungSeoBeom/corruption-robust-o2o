"""PQE-style balanced replay for existing offline and online Replay objects.

This uses PQE's density ratio objective and lazy priority updates, with an
initial online priority calibrated for this project's 5,000-step warmup.
The RIQL-to-SAC learner is separate; this is not the full PQE algorithm.
"""
import numpy as np
import torch
from torch import nn


class SumTree:
    """Batched priority-proportional sampling and deterministic last-write updates."""
    def __init__(self, size):
        if size < 1:
            raise ValueError('Tree size must be positive')
        self.size = int(size)
        self.base = 1 << (self.size - 1).bit_length()
        self.tree = np.zeros(2 * self.base, dtype=np.float64)

    def update(self, indices, values):
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if indices.size != values.size or np.any(indices < 0) or np.any(indices >= self.size):
            raise ValueError('Invalid tree update indices or values')
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Priorities must be finite and nonnegative')
        if not indices.size:
            return
        # NumPy repeated-index assignment is not specified to apply in order.
        # Coalesce duplicates explicitly, preserving the final update per leaf.
        _, last_reverse = np.unique(indices[::-1], return_index=True)
        last = indices.size - 1 - last_reverse
        nodes = indices[last] + self.base
        self.tree[nodes] = values[last]
        while nodes[0] > 1:
            nodes = np.unique(nodes // 2)
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]

    def sample(self, count, rng):
        if count < 1 or not np.isfinite(self.tree[1]) or self.tree[1] <= 0:
            raise ValueError('Sampling requires positive count and priority mass')
        # Stratification follows the official priority replay implementation.
        mass = (np.arange(count) + rng.random(count)) * (self.tree[1] / count)
        nodes = np.ones(count, dtype=np.int64)
        while nodes[0] < self.base:
            left = nodes * 2
            go_right = mass >= self.tree[left]
            mass -= np.where(go_right, self.tree[left], 0)
            nodes = left + go_right
        indices = nodes - self.base
        if np.any(indices >= self.size):
            raise RuntimeError('Priority tree selected an unused leaf')
        return indices


class BalancedReplay:
    def __init__(self, offline, online, device='cpu', seed=0,
                 initial_online_fraction=.75, warmup_steps=5000,
                 ratio_batch_size=256, ratio_lr=3e-4, density_update_interval=1):
        if len(offline) < 1 or not 0 < initial_online_fraction < 1:
            raise ValueError('A nonempty offline replay and fraction in (0, 1) are required')
        if warmup_steps < 0 or ratio_batch_size < 1 or density_update_interval < 1:
            raise ValueError('Invalid warmup or density update settings')
        self.offline, self.online = offline, online
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.n_offline = len(offline)
        self.ratio_batch_size = int(ratio_batch_size)
        self.density_update_interval = int(density_update_interval)
        self.num_updates = 0
        self.initial_online_priority = (self.n_offline * initial_online_fraction /
                                        ((1 - initial_online_fraction) * max(1, warmup_steps)))
        self.max_priority = self.initial_online_priority
        self.priorities = SumTree(self.n_offline + online.capacity)
        self.priorities.update(np.arange(self.n_offline), np.ones(self.n_offline))
        if len(online):
            self.priorities.update(self.n_offline + np.arange(len(online)),
                                   np.full(len(online), self.initial_online_priority))
        obs_dim = offline.data['observations'].shape[1]
        action_dim = offline.data['actions'].shape[1]
        self.weight_net = nn.Sequential(nn.Linear(obs_dim + action_dim, 256), nn.ReLU(),
                                        nn.Linear(256, 256), nn.ReLU(),
                                        nn.Linear(256, 1), nn.ReLU()).to(self.device)
        nn.init.constant_(self.weight_net[-2].bias, 1.)
        self.optimizer = torch.optim.Adam(self.weight_net.parameters(), lr=ratio_lr)

    def add(self, transition):
        """Append online transition, including FIFO overwrites, and assign max priority."""
        position = self.online.position
        self.online.add(transition)
        self.priorities.update([self.n_offline + position], [self.max_priority])

    def sample(self, batch_size):
        if len(self.online) == 0:
            raise ValueError('Collect online transitions before balanced sampling')
        idx = self.priorities.sample(batch_size, self.rng)
        is_offline = idx < self.n_offline
        batch = {}
        for key, offline_data in self.offline.data.items():
            values = np.empty((len(idx),) + offline_data.shape[1:], dtype=offline_data.dtype)
            values[is_offline] = offline_data[idx[is_offline]]
            online_idx = idx[~is_offline] - self.n_offline
            if np.any(online_idx >= len(self.online)):
                raise RuntimeError('Priority tree selected an unwritten online transition')
            values[~is_offline] = self.online.data[key][online_idx]
            batch[key] = torch.as_tensor(values, device=self.device)
        batch['_offline'] = torch.as_tensor(is_offline, dtype=torch.float32, device=self.device)
        batch['_priority_indices'] = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        return batch

    def weight(self, batch):
        return self.weight_net(torch.cat((batch['observations'], batch['actions']), dim=-1))

    def _uniform_sample(self, replay):
        indices = self.rng.integers(len(replay), size=self.ratio_batch_size)
        return {key: torch.as_tensor(values[indices], device=self.device)
                for key, values in replay.data.items()}

    def update(self, batch):
        """Update sampled priorities, then train density net; return scalar diagnostics."""
        off = self._uniform_sample(self.offline)
        on = self._uniform_sample(self.online)
        w_off, w_on = self.weight(off), self.weight(on)
        offline_f_star = -torch.log(2. / (w_off + 1.) + 1e-10)
        online_f_prime = torch.log(2. * w_on / (w_on + 1.) + 1e-10)
        loss = (offline_f_star - online_f_prime).mean()
        with torch.no_grad():
            weights = self.weight(batch)
            priority = (weights.pow(.2) / (w_off.pow(.2).mean() + 1e-10)).clamp(.001, 1000.)
        self.priorities.update(batch['_priority_indices'].detach().cpu().numpy(),
                               priority.detach().cpu().numpy())
        self.max_priority = max(self.max_priority, float(priority.max().item()))
        self.num_updates += 1
        if self.num_updates % self.density_update_interval == 0:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return {'density_loss': float(loss.detach().item()),
                'density_offline_mean': float(w_off.detach().mean().item()),
                'density_online_mean': float(w_on.detach().mean().item()),
                'priority_mean': float(priority.mean().item()),
                'offline_sample_fraction': float(batch['_offline'].mean().item())}
