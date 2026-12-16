"""Five-field FIFO replay and explicit offline/online minibatch mixing."""
import numpy as np
import torch
import random

FIELDS = ('observations', 'actions', 'rewards', 'next_observations', 'terminals')


class Replay:
    def __init__(self, capacity, obs_dim, action_dim, seed=0, arrays=None):
        if capacity < 1:
            raise ValueError('Replay capacity must be positive')
        self.capacity, self.size, self.position = int(capacity), 0, 0
        self.rng = np.random.default_rng(seed)
        self.source_rng = random.Random(seed)
        dimensions = (obs_dim, action_dim, 1, obs_dim, 1)
        self.data = {key: np.empty((capacity, dim), np.float32)
                     for key, dim in zip(FIELDS, dimensions)}
        if arrays is not None:
            self.size = len(arrays['rewards'])
            if not 0 < self.size <= capacity:
                raise ValueError('Initial dataset must fit replay capacity and be nonempty')
            for key in FIELDS:
                value = np.asarray(arrays[key], dtype=np.float32).reshape(self.size, -1)
                if value.shape != self.data[key][:self.size].shape or not np.isfinite(value).all():
                    raise ValueError(f'Invalid replay field: {key}')
                self.data[key][:self.size] = value
            self.position = self.size % capacity

    def __len__(self):
        return self.size

    def add(self, transition):
        for key in FIELDS:
            self.data[key][self.position] = transition[key]
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n, device='cpu', sampler='numpy'):
        if not self.size or n < 1:
            raise ValueError('Sampling requires a nonempty replay and positive batch size')
        if sampler == 'torch':
            indices = torch.randint(self.size, (n,), device=device).cpu().numpy()
        elif sampler == 'without_replacement':
            indices = self.source_rng.sample(range(self.size), n)
        elif sampler == 'numpy':
            indices = self.rng.integers(self.size, size=n)
        else:
            raise ValueError('Unknown replay sampler')
        return {key: torch.as_tensor(value[indices], device=device) for key, value in self.data.items()}


def sample_mixture(offline, online, n, ratio, device='cpu'):
    if n < 1:
        raise ValueError('Batch size must be positive')
    if not 0 <= ratio <= 1:
        raise ValueError('Offline ratio must be in [0, 1]')
    n_offline = int(n * ratio)
    batches = []
    for replay, count, is_offline in ((offline, n_offline, 1.), (online, n - n_offline, 0.)):
        if count:
            batch = replay.sample(count, device)
            batch['_offline'] = torch.full((count,), is_offline, device=device)
            batches.append(batch)
    return {key: torch.cat([batch[key] for batch in batches], dim=0) for key in batches[0]}
