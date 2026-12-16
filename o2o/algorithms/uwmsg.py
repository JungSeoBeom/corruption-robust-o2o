"""UWMSG from https://github.com/YangRui2015/UWMSG at 8d44a3efe1972c318b5ff5fb4b7fc2810e651931.

The source implements offline learning only. Continuing these updates with online
samples is a project adaptation; replay composition is chosen by the runner.
Its uncertainty weight applies only to the critic's TD loss, not the actor.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from .common import Agent, frozen_copy, soft_update
from .iql import EnsembleQ


DEFAULTS = dict(hidden_dim=256, hidden_layers=3, num_critics=10,
                actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4,
                discount=.99, target_update_rate=.005, lcb_ratio=4.,
                uncertainty_ratio=.3, uncertainty_basic=0.,
                uncertainty_min=1., uncertainty_max=10., max_action=1.,
                batch_size=256, offline_sampler='numpy',
                normalize_states=False, online_offline_ratio=0.,
                replay_sampling='with_replacement', initial_collection_steps=5000,
                updates_before_transition=False, updates_per_step=1)


def resolved_config(cfg):
    result = {**DEFAULTS, **cfg}
    result['source_commit'] = '8d44a3efe1972c318b5ff5fb4b7fc2810e651931'
    if result['num_critics'] < 2:
        raise ValueError('UWMSG requires at least two critics for sample standard deviation')
    if result['hidden_layers'] != 3:
        raise ValueError('UWMSG actor and critic require three hidden layers')
    if not 0 < result['uncertainty_min'] <= result['uncertainty_max']:
        raise ValueError('UWMSG uncertainty clipping bounds must be positive and ordered')
    if result['uncertainty_ratio'] < 0:
        raise ValueError('UWMSG uncertainty_ratio must be nonnegative')
    return result


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim, max_action):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
                                   nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                   nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_sigma = nn.Linear(hidden_dim, action_dim)
        for layer in self.trunk[::2]:
            nn.init.constant_(layer.bias, .1)
        for layer in (self.mu, self.log_sigma):
            nn.init.uniform_(layer.weight, -1e-3, 1e-3)
            nn.init.uniform_(layer.bias, -1e-3, 1e-3)
        self.max_action = max_action

    def forward(self, state, deterministic=False, need_log_prob=False):
        hidden = self.trunk(state)
        mu, log_sigma = self.mu(hidden), self.log_sigma(hidden).clamp(-5, 2)
        dist = Normal(mu, log_sigma.exp())
        action = mu if deterministic else dist.rsample()
        squashed = action.tanh()
        log_prob = None
        if need_log_prob:
            log_prob = dist.log_prob(action).sum(-1) - torch.log(1 - squashed.square() + 1e-6).sum(-1)
        return squashed * self.max_action, log_prob


def uncertainty_weights(q_values, cfg):
    """Official detached inverse clipped uncertainty, no batch normalization."""
    sigma = (cfg['uncertainty_basic'] + cfg['uncertainty_ratio'] * q_values.std(dim=0).detach())
    return sigma.clamp(cfg['uncertainty_min'], cfg['uncertainty_max']).reciprocal()


class UWMSG(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device='cpu'):
        cfg = resolved_config(cfg)
        super().__init__(obs_dim, action_dim, cfg, device)
        self.actor = Actor(obs_dim, action_dim, cfg['hidden_dim'], cfg['max_action'])
        self.critic = EnsembleQ(obs_dim, action_dim, cfg['hidden_dim'], 3, cfg['num_critics'])
        self.target_critic = frozen_copy(self.critic)
        self.log_alpha = nn.Parameter(torch.zeros(1))
        self.to(self.device)
        self.optimizers = {
            'actor': torch.optim.Adam(self.actor.parameters(), lr=cfg['actor_lr']),
            'critic': torch.optim.Adam(self.critic.parameters(), lr=cfg['critic_lr']),
            'alpha': torch.optim.Adam([self.log_alpha], lr=cfg['alpha_lr']),
        }

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        state = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.actor(state, deterministic=evaluate)[0].cpu().numpy()

    def update(self, batch):
        s, a, ns = (batch[k].to(self.device) for k in ('observations', 'actions', 'next_observations'))
        reward, done = (batch[k].to(self.device).reshape(-1) for k in ('rewards', 'terminals'))
        with torch.no_grad():
            _, lp = self.actor(s, need_log_prob=True)
        alpha_loss = (-self.log_alpha * (lp - self.action_dim)).mean()
        self.optimizers['alpha'].zero_grad()
        alpha_loss.backward()
        self.optimizers['alpha'].step()
        alpha = self.log_alpha.exp().detach()

        action, lp = self.actor(s, need_log_prob=True)
        q_policy = self.critic(s, action)
        lower_bound = q_policy.mean(0) - self.cfg['lcb_ratio'] * q_policy.std(0)
        actor_loss = (alpha * lp - lower_bound).mean()
        self.optimizers['actor'].zero_grad()
        actor_loss.backward()
        self.optimizers['actor'].step()

        with torch.no_grad():
            next_action, next_lp = self.actor(ns, need_log_prob=True)
            target = reward.unsqueeze(0) + self.cfg['discount'] * (1 - done.unsqueeze(0)) * (
                self.target_critic(ns, next_action) - alpha * next_lp.unsqueeze(0))
        q_values = self.critic(s, a)
        weights = uncertainty_weights(q_values, self.cfg)
        critic_loss = ((q_values - target).square() * weights.unsqueeze(0)).mean(dim=1).sum()
        self.optimizers['critic'].zero_grad()
        critic_loss.backward()
        self.optimizers['critic'].step()
        soft_update(self.critic, self.target_critic, self.cfg['target_update_rate'])
        # Match the source's logging-time RNG consumption.
        with torch.no_grad():
            random_actions = -self.cfg['max_action'] + 2 * self.cfg['max_action'] * torch.rand_like(a)
            q_random_std = self.critic(s, random_actions).std(0).mean().item()
        self.updates += 1
        return {'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
                'alpha_loss': alpha_loss.item(), 'alpha': alpha.item(),
                'weight_min': weights.min().item(), 'weight_max': weights.max().item(),
                'weight_mean': weights.mean().item(),
                'weight_downweighted_fraction': (weights < 1.).float().mean().item(),
                'q_random_std': q_random_std}
