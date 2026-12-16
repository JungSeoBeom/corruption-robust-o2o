"""Small shared numerical and checkpoint helpers; algorithms own their learning rules."""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn


# These fields describe a run or its provenance, not the restored learner.
CHECKPOINT_RUN_KEYS = frozenset({
    'seed', 'offline_steps', 'online_steps', 'device', 'threads',
    'source', 'source_commit', 'source_hyperparameter_row', 'parameter_origin',
    'adaptation', 'implementation',
})


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.extend((nn.Linear(a, b), activation() if i < len(sizes) - 2 else output_activation()))
    return nn.Sequential(*layers)


@torch.no_grad()
def soft_update(source, target, tau):
    for p, q in zip(source.parameters(), target.parameters()):
        q.lerp_(p, tau)


def frozen_copy(module):
    result = copy.deepcopy(module)
    result.requires_grad_(False)
    return result


class Agent(nn.Module):
    def __init__(self, obs_dim, action_dim, cfg, device):
        super().__init__()
        self.obs_dim, self.action_dim = obs_dim, action_dim
        self.cfg = dict(cfg)
        self.device = torch.device(device)
        self.phase, self.updates = 'offline', 0
        self.optimizers, self.schedulers = {}, {}

    def begin_online(self):
        self.phase = 'online'

    def act(self, obs: np.ndarray, evaluate=False) -> np.ndarray:
        raise NotImplementedError

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        raise NotImplementedError

    def checkpoint(self):
        return dict(model=self.state_dict(), optimizers={k:v.state_dict() for k,v in self.optimizers.items()},
                    schedulers={k:v.state_dict() for k,v in self.schedulers.items()}, phase=self.phase,
                    updates=self.updates, cfg=self.cfg)

    def restore(self, state):
        saved_cfg = state.get('cfg')
        if not isinstance(saved_cfg, dict):
            raise ValueError('Checkpoint has no learner configuration to validate')
        expected_cfg = dict(self.cfg)
        if state['phase'] == 'online' and self.phase != 'online' and expected_cfg.get('network_style') == 'wsrl':
            # WSRL disables max backup at its normal offline -> online boundary.
            expected_cfg['max_target_backup'] = False
        missing = object()
        differences = [key for key in sorted(saved_cfg.keys() | expected_cfg.keys())
                       if key not in CHECKPOINT_RUN_KEYS and saved_cfg.get(key, missing) != expected_cfg.get(key, missing)]
        if differences:
            details = ', '.join(f'{key} (saved={saved_cfg.get(key, "<missing>")!r}, current={expected_cfg.get(key, "<missing>")!r})'
                                for key in differences)
            raise ValueError(f'Checkpoint learner configuration differs: {details}')
        if state['phase'] == 'online' and self.phase != 'online':
            self.begin_online()
        self.load_state_dict(state['model'])
        for k,v in state['optimizers'].items():
            self.optimizers[k].load_state_dict(v)
        for k,v in state.get('schedulers', {}).items():
            self.schedulers[k].load_state_dict(v)
        self.phase, self.updates = state['phase'], state['updates']
