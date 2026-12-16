"""RIQL author's deterministic offline learner; data protocol is runner-owned.

Reference: https://github.com/YangRui2015/RIQL/blob/main/RIQL.py and
RIQL_config.py. Offline-to-online handoff is an independent adaptation.
"""
import torch
from torch import nn
from .common import Agent, frozen_copy
from .iql import DEFAULTS, EnsembleQ, Value


@torch.no_grad()
def official_soft_update(source, target, tau):
    # Preserve the reference arithmetic order, including float32 rounding.
    for source_param, target_param in zip(source.parameters(), target.parameters()):
        target_param.copy_((1 - tau) * target_param + tau * source_param)


def official_config(cfg):
    result = {**DEFAULTS, **cfg}
    rows = {
        'observations': {'halfcheetah': (5, .1, .1), 'hopper': (3, .1, .25), 'walker2d': (5, .1, .25)},
        'actions': {'halfcheetah': (3, .5, .25), 'hopper': (5, .1, .25), 'walker2d': (5, .5, .1)},
        'rewards': {'halfcheetah': (5, 3., .25), 'hopper': (3, 1., .25), 'walker2d': (5, 3., .1)},
        'dynamics': {'halfcheetah': (5, 3., .25), 'hopper': (5, 1., .5), 'walker2d': (3, 1., .25)},
    }
    condition = cfg.get('corruption_target') if cfg.get('corruption') == 'random' else 'clean'
    domain = next((name for name in ('halfcheetah', 'hopper', 'walker2d')
                   if name in str(cfg.get('env', '')).lower()), None)
    if domain is None:
        raise ValueError('Unsupported environment for the official RIQL profile')
    if condition != 'clean' and condition not in rows:
        raise ValueError('Unsupported RIQL corruption condition')
    critics, sigma, quantile = rows[condition][domain] if condition != 'clean' else (5, 1., .25)
    result.update(num_critics=critics, sigma=sigma, quantile=quantile,
                  deterministic_policy=True, offline_sampler='numpy_global',
                  replay_sampling='with_replacement',
                  normalize_states=True, normalization_epsilon=.001,
                  source='YangRui2015/RIQL', source_commit='cc07d81201e4cd44415560523fcd719f57bbf12c',
                  implementation='riql_official_deterministic',
                  source_hyperparameter_row=f'random/{condition}/{domain}' if condition != 'clean' else 'official_clean_defaults')
    for key in ('actor_lr', 'critic_lr', 'value_lr'):
        result.setdefault(key, result['learning_rate'])
    return result


class MLP(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, action_dim), nn.Tanh())

    def forward(self, obs):
        return self.net(obs)


class DeterministicPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = MLP(obs_dim, action_dim, hidden_dim)

    def forward(self, obs):
        return self.net(obs)


class OfficialRIQL(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device='cpu'):
        cfg = official_config(cfg)
        super().__init__(obs_dim, action_dim, cfg, device)
        if cfg['hidden_layers'] != 2:
            raise ValueError('RIQL official network uses two hidden layers')
        dims = (cfg['hidden_dim'], cfg['hidden_layers'])
        # Official initialization order: Q, V, actor (important for RNG).
        self.critic = EnsembleQ(obs_dim, action_dim, *dims, cfg['num_critics'])
        self.value = Value(obs_dim, *dims)
        self.actor = DeterministicPolicy(obs_dim, action_dim, cfg['hidden_dim'])
        self.target_critic = frozen_copy(self.critic)
        self.to(self.device)
        self.optimizers = {name: torch.optim.Adam(module.parameters(), lr=cfg[lr])
                           for name, module, lr in (('actor', self.actor, 'actor_lr'),
                                                    ('critic', self.critic, 'critic_lr'),
                                                    ('value', self.value, 'value_lr'))}
        self.schedulers['actor'] = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizers['actor'], max(1, cfg['offline_steps']))

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.actor(x).clamp(-1., 1.).cpu().numpy()

    def update(self, batch):
        s, a, ns = (batch[k] for k in ('observations', 'actions', 'next_observations'))
        r, done = batch['rewards'].reshape(-1), batch['terminals'].reshape(-1)
        with torch.no_grad():
            next_v = self.value(ns)
            target_q = torch.quantile(self.target_critic(s, a), self.cfg['quantile'], dim=0)
        advantage = target_q - self.value(s)
        v_loss = (torch.where(advantage > 0, self.cfg['expectile'], 1-self.cfg['expectile'])
                  * advantage.square()).mean()
        self.optimizers['value'].zero_grad(set_to_none=True)
        v_loss.backward()
        self.optimizers['value'].step()
        targets = (r + (1-done) * self.cfg['discount'] * next_v).clamp(-100, 1000)
        diff = (targets.unsqueeze(0) - self.critic(s, a)).abs()
        threshold = 1 / self.cfg['sigma'] ** 2
        q_loss = torch.where(diff < threshold, .5 * diff.square() / threshold,
                             diff - .5 * threshold).mean()
        self.optimizers['critic'].zero_grad(set_to_none=True)
        q_loss.backward()
        self.optimizers['critic'].step()
        official_soft_update(self.critic, self.target_critic, self.cfg['target_update_rate'])
        weights = (self.cfg['beta'] * advantage.detach()).exp().clamp(max=100)
        actor_loss = (weights * (self.actor(s) - a).square().sum(dim=-1)).mean()
        self.optimizers['actor'].zero_grad(set_to_none=True)
        actor_loss.backward()
        self.optimizers['actor'].step()
        self.schedulers['actor'].step()
        self.updates += 1
        return dict(critic_loss=q_loss.item(), value_loss=v_loss.item(), actor_loss=actor_loss.item())
