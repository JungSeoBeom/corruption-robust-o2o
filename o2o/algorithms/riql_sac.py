"""SAC finetuning initialized from the public RPEX-style RIQL learner.

The RIQL actor samples Normal(tanh(mu), sigma), while SAC samples
 tanh(Normal(mu, sigma)). Copying weights preserves deterministic actions,
not the stochastic action distribution. This is an RIQL-to-SAC adaptation,
not a reproduction of WSRL's pretraining or network architecture.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .common import Agent, frozen_copy, soft_update
from .iql import EnsembleQ, GaussianPolicy


class RIQLSAC(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device='cpu'):
        cfg = dict(cfg)
        cfg.setdefault('actor_lr', 3e-4)
        cfg.setdefault('critic_lr', 3e-4)
        cfg.setdefault('temperature_lr', 3e-4)
        cfg.setdefault('discount', .99)
        cfg.setdefault('target_update_rate', .005)
        cfg.setdefault('batch_size', 256)
        cfg.setdefault('initial_alpha', 1.)
        cfg.setdefault('target_entropy', -action_dim)
        cfg.setdefault('updates_per_step', 1)
        cfg['pretrained_num_critics'] = cfg.get('num_critics')
        cfg['num_critics'] = 2
        cfg['actor_distribution'] = 'tanh_squashed_gaussian_state_independent_std'
        cfg['checkpoint_handoff'] = 'actor_and_first_two_critic_members'
        super().__init__(obs_dim, action_dim, cfg, device)
        dims = (cfg.get('hidden_dim', 256), cfg.get('hidden_layers', 2))
        self.actor = GaussianPolicy(obs_dim, action_dim, *dims)
        self.critic = EnsembleQ(obs_dim, action_dim, *dims, 2)
        self.target_critic = frozen_copy(self.critic)
        if cfg['initial_alpha'] <= 0:
            raise ValueError('initial_alpha must be positive')
        self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg['initial_alpha']), dtype=torch.float32))
        self.to(self.device)
        self.optimizers = {
            'actor': torch.optim.Adam(self.actor.parameters(), lr=cfg['actor_lr']),
            'critic': torch.optim.Adam(self.critic.parameters(), lr=cfg['critic_lr']),
            'temperature': torch.optim.Adam([self.log_alpha], lr=cfg['temperature_lr']),
        }

    def load_riql(self, model):
        """Copy all actor weights and the first two RIQL Q/target-Q members."""
        actor = {k[len('actor.'):]: v for k, v in model.items() if k.startswith('actor.')}
        self.actor.load_state_dict(actor, strict=True)
        for name in ('critic', 'target_critic'):
            module = getattr(self, name)
            prefix = name + '.'
            source = {k[len(prefix):]: v for k, v in model.items() if k.startswith(prefix)}
            expected = module.state_dict()
            if source.keys() != expected.keys():
                raise ValueError(f'RIQL {name} checkpoint fields do not match')
            sliced = {}
            for key, value in source.items():
                if value.ndim != expected[key].ndim or value.shape[0] < 2 or value.shape[1:] != expected[key].shape[1:]:
                    raise ValueError(f'RIQL {name}.{key} shape cannot initialize twin SAC')
                sliced[key] = value[:2]
            module.load_state_dict(sliced, strict=True)

    def load_iql(self, model):
        """Copy standard IQL's actor and both Q/target-Q networks into SAC."""
        actor = {k[len('actor.'):]: v for k, v in model.items() if k.startswith('actor.')}
        actor['mean_linear.weight'] = actor.pop('mean_linear.0.weight')
        actor['mean_linear.bias'] = actor.pop('mean_linear.0.bias')
        self.actor.load_state_dict(actor, strict=True)
        for name in ('critic', 'target_critic'):
            module = getattr(self, name)
            converted = {}
            for key, expected in module.state_dict().items():
                _, index, field = key.split('.')
                members = [model[f'{name}.q{i}.{index}.{field}'] for i in (1, 2)]
                if field == 'weight':
                    value = torch.stack([member.T for member in members])
                else:
                    value = torch.stack(members).unsqueeze(1)
                if value.shape != expected.shape:
                    raise ValueError(f'IQL {name}.{key} shape cannot initialize twin SAC')
                converted[key] = value
            module.load_state_dict(converted, strict=True)

    def _sample(self, observations):
        mean = self.actor.mean_linear(self.actor.net(observations))
        log_std = self.actor.log_std.clamp(-5, 2).expand_as(mean)
        dist = Normal(mean, log_std.exp())
        raw = dist.rsample()
        # Stable log(1 - tanh(raw)^2), including saturated actions.
        log_prob = (dist.log_prob(raw) - 2 * (math.log(2) - raw - F.softplus(-2 * raw))).sum(-1)
        return raw.tanh(), log_prob

    @torch.no_grad()
    def act(self, obs: np.ndarray, evaluate=False):
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if evaluate:
            action = self.actor.mean_linear(self.actor.net(observations)).tanh()
        else:
            action, _ = self._sample(observations)
        return action.cpu().numpy()

    def update(self, batch):
        s, a, ns = (batch[k] for k in ('observations', 'actions', 'next_observations'))
        reward, terminal = (batch[k].reshape(-1) for k in ('rewards', 'terminals'))
        alpha = self.log_alpha.exp()
        with torch.no_grad():
            next_action, next_log_prob = self._sample(ns)
            target_q = self.target_critic(ns, next_action).min(0).values
            target = reward + self.cfg['discount'] * (1 - terminal) * (target_q - alpha * next_log_prob)
        critic_loss = (self.critic(s, a) - target.unsqueeze(0)).square().mean(dim=1).sum()
        self.optimizers['critic'].zero_grad(set_to_none=True)
        critic_loss.backward()
        self.optimizers['critic'].step()
        self.critic.requires_grad_(False)
        action, log_prob = self._sample(s)
        actor_loss = (alpha.detach() * log_prob - self.critic(s, action).min(0).values).mean()
        self.optimizers['actor'].zero_grad(set_to_none=True)
        actor_loss.backward()
        self.optimizers['actor'].step()
        self.critic.requires_grad_(True)
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.cfg['target_entropy'])).mean()
        self.optimizers['temperature'].zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.optimizers['temperature'].step()
        soft_update(self.critic, self.target_critic, self.cfg['target_update_rate'])
        self.updates += 1
        return {'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
                'temperature_loss': alpha_loss.item(), 'alpha': self.log_alpha.exp().item()}
