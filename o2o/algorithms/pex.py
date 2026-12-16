"""PEX port: https://github.com/Haichao-Zhang/PEX at b0ae11e17e5fd9ae38840748ce043aff895e952b.

The runner is responsible for the source recipe's half-offline, half-online
replay, collection and normalization. The offline phase is PEX's own IQL
implementation, whose optimizer/update order differs from JAX IQL.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from .common import Agent, frozen_copy, soft_update
from .iql import GaussianPolicy, Value, _mlp, epsilon_sample
from .iql_standard import IQL, resolved_config as iql_config


def resolved_config(cfg):
    defaults = dict(beta=10., inv_temperature=10., normalize_states=False,
                    action_execution='raw', online_offline_ratio=.5,
                    initial_collection_steps=5000,
                    updates_before_transition=True,
                    online_evaluation_epsilon=.1)
    result = iql_config({**defaults, **cfg})
    result['implementation'] = 'pex_official_pytorch_port'
    result['source_commit'] = 'b0ae11e17e5fd9ae38840748ce043aff895e952b'
    return result


class DoubleCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_layers):
        super().__init__()
        dims = [obs_dim + action_dim] + [hidden_dim] * hidden_layers + [1]
        self.q1 = _mlp(dims)
        self.q2 = _mlp(dims)

    def forward(self, observations, actions):
        sa = torch.cat((observations, actions), -1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


class PEX(IQL):
    def __init__(self, obs_dim, action_dim, cfg, device='cpu'):
        Agent.__init__(self, obs_dim, action_dim, resolved_config(cfg), device)
        dims = (self.cfg['hidden_dim'], self.cfg['hidden_layers'])
        self.actor = GaussianPolicy(obs_dim, action_dim, *dims)
        self.critic = DoubleCritic(obs_dim, action_dim, *dims)
        self.value = Value(obs_dim, *dims)
        self.target_critic = frozen_copy(self.critic)
        self.offline_actor = None
        self.to(self.device)
        self._optimizers()
        self.schedulers['actor'] = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizers['actor'], max(1, self.cfg['offline_steps']))

    def begin_online(self):
        if self.phase == 'online':
            return
        self.offline_actor = frozen_copy(self.actor).eval()
        # The official online program is a fresh, seeded process. It initializes
        # a fresh online policy and only loads the offline policy and Q/V weights.
        torch.manual_seed(self.cfg.get('seed', 0))
        dims = (self.cfg['hidden_dim'], self.cfg['hidden_layers'])
        self.actor = GaussianPolicy(self.obs_dim, self.action_dim, *dims).to(self.device)
        DoubleCritic(self.obs_dim, self.action_dim, *dims)
        Value(self.obs_dim, *dims)
        self._optimizers()
        self.schedulers = {}
        self.phase = 'online'

    def expansion_action(self, observations, evaluate=False):
        offline = self.offline_actor.act(observations, deterministic=True)
        epsilon = self.cfg['online_evaluation_epsilon'] if evaluate else 1.
        online = epsilon_sample(self.actor(observations), epsilon)
        q_offline = torch.minimum(*self.critic(observations, offline))
        q_online = torch.minimum(*self.critic(observations, online))
        logits = torch.stack((q_offline, q_online), -1) * self.cfg['inv_temperature']
        choice = epsilon_sample(Categorical(logits=logits), epsilon).unsqueeze(-1)
        return (1 - choice) * offline + choice * online

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if self.phase == 'offline':
            return self.actor.act(observations, deterministic=evaluate).cpu().numpy()
        single = observations.ndim == 1
        actions = self.expansion_action(observations.unsqueeze(0) if single else observations, evaluate)
        return (actions.squeeze(0) if single else actions).cpu().numpy()

    def update(self, batch):
        s, a, ns = (batch[k] for k in ('observations', 'actions', 'next_observations'))
        r, done = (batch[k].reshape(-1) for k in ('rewards', 'terminals'))
        with torch.no_grad():
            target_q = torch.minimum(*self.target_critic(s, a))
            next_v = self.value(ns)
        advantage = target_q - self.value(s)
        value_loss = (torch.where(advantage > 0, self.cfg['expectile'],
                                  1 - self.cfg['expectile']) * advantage.square()).mean()
        self.optimizers['value'].zero_grad(set_to_none=True)
        value_loss.backward()
        self.optimizers['value'].step()

        targets = r + (1 - done) * self.cfg['discount'] * next_v
        q1, q2 = self.critic(s, a)
        critic_loss = ((q1 - targets).square() + (q2 - targets).square()).mean() / 2
        self.optimizers['critic'].zero_grad(set_to_none=True)
        critic_loss.backward()
        self.optimizers['critic'].step()
        soft_update(self.critic, self.target_critic, self.cfg['target_update_rate'])

        if self.phase == 'online':
            with torch.no_grad():
                a = self.expansion_action(s)
                advantage = torch.minimum(*self.target_critic(s, a)) - self.value(s)
        weights = (self.cfg['beta'] * advantage.detach()).exp().clamp(max=100.)
        actor_loss = -(weights * self.actor(s).log_prob(a.detach())).mean()
        self.optimizers['actor'].zero_grad(set_to_none=True)
        actor_loss.backward()
        self.optimizers['actor'].step()
        if 'actor' in self.schedulers:
            self.schedulers['actor'].step()
        self.updates += 1
        return dict(critic_loss=critic_loss.item(), value_loss=value_loss.item(),
                    actor_loss=actor_loss.item(),
                    td_error=((q1 - targets).abs() + (q2 - targets).abs()).mean().item() / 2)
