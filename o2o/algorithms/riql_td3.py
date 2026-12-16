"""Official TD3 updates with a deterministic RIQL/IQL checkpoint handoff.

Update rules and defaults follow sfujim/TD3 at
34770ccdcb51df6f6c7d85c1ba7e40d71b940d16 (reference/td3).
The actor reuses the pretrained tanh mean network; its Gaussian log standard
deviation is discarded. RIQL's first two Q members, or IQL's twin Q networks,
are transferred with their offline target-Q weights. Preserving that target
lag is a project adaptation for the SAC/TD3 comparison: the original TD3 load
method instead resets its target critic to its current critic. Actor targets
start from the transferred mean policy; online optimizers start fresh.

Actions are normalized to [-1, 1]. Replay timing and pretraining belong to the
runner; this is online TD3 finetuning, not an offline TD3 algorithm or a claim
of reproducing the author's complete from-scratch training recipe.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from .common import Agent, frozen_copy
from .iql import EnsembleQ, _mlp


SOURCE_COMMIT = '34770ccdcb51df6f6c7d85c1ba7e40d71b940d16'


def resolved_config(cfg):
    result = dict(hidden_dim=256, hidden_layers=2, actor_lr=3e-4,
                  critic_lr=3e-4, discount=.99, target_update_rate=.005,
                  batch_size=256, policy_noise=.2, noise_clip=.5,
                  policy_freq=2, exploration_noise=.1, updates_per_step=1)
    result.update(cfg)
    for key in ('actor_lr', 'critic_lr'):
        if not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for key in ('discount', 'target_update_rate'):
        if not math.isfinite(result[key]) or not 0 <= result[key] <= 1:
            raise ValueError(f'{key} must be finite and in [0, 1]')
    for key in ('policy_noise', 'noise_clip', 'exploration_noise'):
        if not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError(f'{key} must be nonnegative and finite')
    for key in ('hidden_dim', 'hidden_layers', 'batch_size', 'policy_freq', 'updates_per_step'):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    result.setdefault('pretrained_num_critics', result.get('num_critics'))
    result['num_critics'] = 2
    result['actor_distribution'] = 'deterministic_tanh_mean'
    result['checkpoint_handoff'] = 'actor_mean_and_first_two_critic_members'
    result['target_initialization'] = 'transferred_actor_mean_and_offline_target_critic'
    result['online_algorithm'] = 'td3'
    if result.get('source_commit') not in (None, SOURCE_COMMIT):
        result.setdefault('pretrained_source_commit', result['source_commit'])
    result['implementation'] = 'sfujim_td3_riql_iql_finetuning'
    result['source_commit'] = SOURCE_COMMIT
    result['td3_source_commit'] = SOURCE_COMMIT
    return result


class DeterministicPolicy(nn.Module):
    """The mean network used by the pretrained RIQL/IQL Gaussian actors."""
    def __init__(self, obs_dim, action_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        self.net = _mlp([obs_dim] + [hidden_dim] * hidden_layers)
        self.net.append(nn.ReLU())
        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, observations):
        return self.mean_linear(self.net(observations)).tanh()


class RIQLTD3(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device='cpu'):
        cfg = resolved_config(cfg)
        super().__init__(obs_dim, action_dim, cfg, device)
        dims = (cfg['hidden_dim'], cfg['hidden_layers'])
        self.actor = DeterministicPolicy(obs_dim, action_dim, *dims)
        self.actor_target = frozen_copy(self.actor)
        self.critic = EnsembleQ(obs_dim, action_dim, *dims, 2)
        self.target_critic = frozen_copy(self.critic)
        self.to(self.device)
        self._optimizers()

    def _optimizers(self):
        self.optimizers = {
            'actor': torch.optim.Adam(self.actor.parameters(), lr=self.cfg['actor_lr']),
            'critic': torch.optim.Adam(self.critic.parameters(), lr=self.cfg['critic_lr']),
        }

    def _finish_handoff(self):
        self.actor_target.load_state_dict(self.actor.state_dict(), strict=True)
        self.updates = 0
        self._optimizers()

    def load_riql(self, model):
        """Transfer deterministic means and the first two Q/target-Q members."""
        actor = {key[len('actor.'):]: value for key, value in model.items()
                 if key.startswith('actor.')}
        actor.pop('log_std', None)
        self.actor.load_state_dict(actor, strict=True)
        for name in ('critic', 'target_critic'):
            module = getattr(self, name)
            prefix = name + '.'
            source = {key[len(prefix):]: value for key, value in model.items()
                      if key.startswith(prefix)}
            expected = module.state_dict()
            if source.keys() != expected.keys():
                raise ValueError(f'RIQL {name} checkpoint fields do not match')
            sliced = {}
            for key, value in source.items():
                if (value.ndim != expected[key].ndim or value.shape[0] < 2
                        or value.shape[1:] != expected[key].shape[1:]):
                    raise ValueError(f'RIQL {name}.{key} shape cannot initialize twin TD3')
                sliced[key] = value[:2]
            module.load_state_dict(sliced, strict=True)
        self._finish_handoff()

    def load_iql(self, model):
        """Transfer standard IQL's deterministic means and both Q/target-Qs."""
        actor = {key[len('actor.'):]: value for key, value in model.items()
                 if key.startswith('actor.')}
        actor.pop('log_std', None)
        actor['mean_linear.weight'] = actor.pop('mean_linear.0.weight')
        actor['mean_linear.bias'] = actor.pop('mean_linear.0.bias')
        self.actor.load_state_dict(actor, strict=True)
        for name in ('critic', 'target_critic'):
            module = getattr(self, name)
            converted = {}
            for key, expected in module.state_dict().items():
                _, index, field = key.split('.')
                members = [model[f'{name}.q{i}.{index}.{field}'] for i in (1, 2)]
                value = (torch.stack([member.T for member in members]) if field == 'weight'
                         else torch.stack(members).unsqueeze(1))
                if value.shape != expected.shape:
                    raise ValueError(f'IQL {name}.{key} shape cannot initialize twin TD3')
                converted[key] = value
            module.load_state_dict(converted, strict=True)
        self._finish_handoff()

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action = self.actor(observations).cpu().numpy()
        if not evaluate:
            # The official main.py adds exploration with NumPy, separately from
            # the Torch target-policy smoothing noise used inside TD3.train.
            action = action + np.random.normal(0., self.cfg['exploration_noise'], size=action.shape)
        return np.clip(action, -1., 1.).astype(np.float32)

    @torch.no_grad()
    def _update_targets(self):
        # Match the official arithmetic and delay both target networks together.
        tau = self.cfg['target_update_rate']
        for source, target in ((self.critic, self.target_critic), (self.actor, self.actor_target)):
            for parameter, target_parameter in zip(source.parameters(), target.parameters()):
                target_parameter.copy_(tau * parameter + (1. - tau) * target_parameter)

    def update(self, batch):
        s, a, ns = (batch[key] for key in ('observations', 'actions', 'next_observations'))
        reward, terminal = (batch[key].reshape(-1) for key in ('rewards', 'terminals'))
        self.updates += 1
        with torch.no_grad():
            noise = (torch.randn_like(a) * self.cfg['policy_noise']).clamp(
                -self.cfg['noise_clip'], self.cfg['noise_clip'])
            next_action = (self.actor_target(ns) + noise).clamp(-1., 1.)
            target_q = self.target_critic(ns, next_action).min(0).values
            target = reward + (1. - terminal) * self.cfg['discount'] * target_q
        current_q = self.critic(s, a)
        critic_loss = (current_q - target.unsqueeze(0)).square().mean(dim=1).sum()
        self.optimizers['critic'].zero_grad(set_to_none=True)
        critic_loss.backward()
        self.optimizers['critic'].step()
        actor_updated = self.updates % self.cfg['policy_freq'] == 0
        actor_loss_value = 0.
        if actor_updated:
            actor_loss = -self.critic(s, self.actor(s))[0].mean()
            self.optimizers['actor'].zero_grad(set_to_none=True)
            actor_loss.backward()
            self.optimizers['actor'].step()
            actor_loss_value = actor_loss.item()
            self._update_targets()
        return dict(critic_loss=critic_loss.item(), actor_loss=actor_loss_value,
                    actor_updated=float(actor_updated),
                    td_error=(current_q.detach() - target.unsqueeze(0)).abs().mean().item())
