"""PyTorch port of official IQL learner (ikostrikov/implicit_q_learning).

https://github.com/ikostrikov/implicit_q_learning (learner.py, actor.py,
critic.py, policy.py, value_net.py, configs/mujoco_config.py). Source is JAX;
initialization and RNG streams are not bit-identical. The official finetune
script keeps the optimizer across phases, uses a retained replay buffer, and
its finetuning config disables actor LR decay. This implementation follows
that optimizer behavior. The default disables observation normalization, as
in the official fine-tuning script; RIQL/TRACER runs in this project use state
normalization. Data processing and replay are otherwise owned by the runner.
The official script additionally normalizes MuJoCo rewards and clips offline
dataset actions, which this project's shared data protocol does not apply.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal

from .common import Agent, frozen_copy, soft_update

DEFAULTS = dict(hidden_dim=256, hidden_layers=2, batch_size=256, learning_rate=3e-4,
                expectile=.7, beta=3., discount=.99, target_update_rate=.005,
                offline_steps=1_000_000, online_steps=500_000, opt_decay_schedule=None,
                normalize_states=False, normalization_epsilon=.001,
                offline_sampler='torch', replay_sampling='with_replacement',
                action_execution='clip', initial_collection_steps=5000,
                online_offline_ratio=0., updates_before_transition=False,
                updates_per_step=1)


def resolved_config(cfg):
    result = {**DEFAULTS, **cfg}
    for key in ('actor_lr', 'critic_lr', 'value_lr'):
        result.setdefault(key, result['learning_rate'])
    result['implementation'] = 'pytorch_iql_official_jax_learner_port'
    if not 0 < result['expectile'] < 1:
        raise ValueError('expectile must be in (0, 1)')
    if result['beta'] <= 0:
        raise ValueError('beta must be positive')
    if result['opt_decay_schedule'] not in (None, 'cosine'):
        raise ValueError('opt_decay_schedule must be null or cosine')
    return result


def _network(sizes, activate_final=False):
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        layer = nn.Linear(n_in, n_out)
        # Flax default_init() uses an orthogonal kernel with gain sqrt(2).
        nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.))
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if i < len(sizes) - 2 or activate_final:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        self.net = _network([obs_dim] + [hidden_dim] * hidden_layers, activate_final=True)
        self.mean_linear = _network([hidden_dim, action_dim])
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, observations):
        mean = self.mean_linear(self.net(observations)).tanh()
        return Independent(Normal(mean, self.log_std.clamp(-5, 2).exp()), 1)

    def act(self, observations, deterministic=False):
        dist = self(observations)
        return dist.mean if deterministic else dist.sample()


class DoubleCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        sizes = [obs_dim + action_dim] + [hidden_dim] * hidden_layers + [1]
        self.q1 = _network(sizes)
        self.q2 = _network(sizes)

    def forward(self, observations, actions):
        x = torch.cat((observations, actions), -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Value(nn.Module):
    def __init__(self, obs_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        self.v = _network([obs_dim] + [hidden_dim] * hidden_layers + [1])

    def forward(self, observations):
        return self.v(observations).squeeze(-1)


class IQL(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device='cpu'):
        cfg = resolved_config(cfg)
        super().__init__(obs_dim, action_dim, cfg, device)
        dims = (cfg['hidden_dim'], cfg['hidden_layers'])
        self.actor = GaussianPolicy(obs_dim, action_dim, *dims)
        self.critic = DoubleCritic(obs_dim, action_dim, *dims)
        self.value = Value(obs_dim, *dims)
        self.target_critic = frozen_copy(self.critic)
        self.to(self.device)
        self._optimizers()
        if cfg['opt_decay_schedule'] == 'cosine':
            # optax.cosine_decay_schedule remains at zero after the horizon.
            self.schedulers['actor'] = torch.optim.lr_scheduler.LambdaLR(
                self.optimizers['actor'], lambda step: .5 * (1 + math.cos(
                    math.pi * min(step, max(1, cfg['offline_steps'])) / max(1, cfg['offline_steps']))))

    def _optimizers(self):
        self.optimizers = {name: torch.optim.Adam(module.parameters(), lr=self.cfg[lr])
                           for name, module, lr in (('actor', self.actor, 'actor_lr'),
                                                    ('critic', self.critic, 'critic_lr'),
                                                    ('value', self.value, 'value_lr'))}

    def begin_online(self):
        super().begin_online()

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        # Official IQL clips environmental actions after sampling.
        return self.actor.act(observations, deterministic=evaluate).clamp(-1, 1).cpu().numpy()

    def _actor_terms(self, observations, actions, advantage):
        return actions, advantage

    def update(self, batch):
        s, a, ns = (batch[k] for k in ('observations', 'actions', 'next_observations'))
        r, done = (batch[k].reshape(-1) for k in ('rewards', 'terminals'))
        with torch.no_grad():
            q1, q2 = self.target_critic(s, a)
            target_q = torch.minimum(q1, q2)
        difference = target_q - self.value(s)
        value_loss = (torch.where(difference > 0, self.cfg['expectile'], 1 - self.cfg['expectile'])
                      * difference.square()).mean()
        self.optimizers['value'].zero_grad(set_to_none=True)
        value_loss.backward()
        self.optimizers['value'].step()

        # The official learner updates V before using it for actor and Q targets.
        with torch.no_grad():
            advantage = target_q - self.value(s)
            targets = r + (1 - done) * self.cfg['discount'] * self.value(ns)
        actions, advantage = self._actor_terms(s, a, advantage)
        weights = (self.cfg['beta'] * advantage.detach()).exp().clamp(max=100.)
        actor_loss = -(weights * self.actor(s).log_prob(actions.detach())).mean()
        self.optimizers['actor'].zero_grad(set_to_none=True)
        actor_loss.backward()
        self.optimizers['actor'].step()
        if 'actor' in self.schedulers:
            self.schedulers['actor'].step()

        q1, q2 = self.critic(s, a)
        critic_loss = ((q1 - targets).square() + (q2 - targets).square()).mean()
        self.optimizers['critic'].zero_grad(set_to_none=True)
        critic_loss.backward()
        self.optimizers['critic'].step()
        soft_update(self.critic, self.target_critic, self.cfg['target_update_rate'])
        self.updates += 1
        return dict(critic_loss=critic_loss.item(), value_loss=value_loss.item(),
                    actor_loss=actor_loss.item(), td_error=((q1 - targets).abs() + (q2 - targets).abs()).mean().item() / 2)
