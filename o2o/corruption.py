"""Shared raw-coordinate replay poisoning; simulator and evaluation stay clean.

Offline formulas and random draw order follow RIQL/RPEX. Online state noise
uses clean offline raw-data standard deviations for every learner. This common
comparison protocol differs from literal RPEX attacks in normalized coordinates.
"""
from __future__ import annotations
import numpy as np

FIELDS = {'observations': 'observations', 'actions': 'actions', 'rewards': 'rewards', 'dynamics': 'next_observations'}
CORRUPTION_PROTOCOL = 'raw_clean_offline_std_v1'


class Corruption:
    def __init__(self, clean, kind='clean', target='observations', seed=0, offline_rate=.3,
                 online_rate=0., epsilon=1.):
        if kind not in ('clean', 'random'):
            raise ValueError('Supported corruption: clean, random. No unverified adversarial substitute.')
        self.kind, self.target = kind, target
        self.offline_rate, self.online_rate, self.epsilon = offline_rate, online_rate, epsilon
        if target not in FIELDS or not 0 <= offline_rate <= 1 or not 0 <= online_rate <= 1 or not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError('Invalid corruption target/rate/epsilon')
        # Separate phase streams: regenerating offline data never advances online noise.
        self.offline_rng, self.online_rng = np.random.RandomState(seed), np.random.RandomState(seed)
        # Fit before poisoning and independently of any learner's normalization.
        self.std = {k: np.std(v, axis=0) for k,v in clean.items() if k in FIELDS.values()}
        self.offline_changed, self.online_selected = 0, 0

    def offline(self, clean):
        result = {k: v.copy() for k,v in clean.items()}
        if self.kind == 'clean':
            return result
        n = len(result['rewards'])
        selected = self.offline_rng.random_sample(n) < self.offline_rate
        key = FIELDS[self.target]
        if self.target == 'rewards':
            result[key][selected] = self.offline_rng.uniform(-self.epsilon, self.epsilon,
                                                            size=result[key][selected].shape) * 30
        else:
            noise = self.offline_rng.uniform(-self.epsilon, self.epsilon, size=result[key][selected].shape)
            result[key][selected] += noise * self.std[key]
        changed = (result[key] != clean[key]).reshape(n, -1).any(axis=1)
        self.offline_changed = int(changed.sum())
        return result

    def online(self, transition):
        result = {k: np.asarray(v, dtype=np.float32).copy() for k,v in transition.items()}
        if self.kind == 'clean':
            return result
        selected = self.online_rng.uniform(0, 1) < self.online_rate
        key = FIELDS[self.target]
        if self.target == 'rewards':
            # Published RPEX code uses [-30,30] online, independent of epsilon.
            candidate = self.online_rng.uniform(-1, 1, size=result[key].shape) * 30
        else:
            scale = self.std[key]
            candidate = result[key] + self.epsilon * self.online_rng.uniform(-1, 1, size=result[key].shape) * scale
        # Public corrupt_trans draws a candidate even on unselected transitions.
        # Keeping this draw order prevents a different mask/noise stream.
        if selected:
            self.online_selected += 1
            result[key] = np.asarray(candidate, dtype=np.float32)
        return result


class Normalizer:
    def __init__(self, data, enabled=False, epsilon=1e-3, fit='observations'):
        self.enabled = enabled
        x = np.concatenate((data['observations'], data['next_observations'])) if fit == 'both' else data['observations']
        self.mean = x.mean(0) if enabled else np.zeros(x.shape[1], np.float32)
        self.scale = x.std(0) + epsilon if enabled else np.ones(x.shape[1], np.float32)

    def __call__(self, x):
        return ((np.asarray(x) - self.mean) / self.scale).astype(np.float32)

    def transform(self, arrays):
        return {k: self(v) if k in ('observations', 'next_observations') else v.copy() for k,v in arrays.items()}
