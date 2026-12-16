"""Deterministic IQL baseline from YangRui2015/RIQL's IQL.py."""
import torch
from torch import nn
from .common import Agent, frozen_copy
from .iql import DEFAULTS
from .riql_official import DeterministicPolicy, official_soft_update


def official_iql_config(cfg):
    result = {**DEFAULTS, **cfg}
    # Keep existing normalized runs compatible; the original IQL setting is
    # selected explicitly with --set normalize_states=false.
    result.update(deterministic_policy=True, num_critics=2, offline_sampler='numpy_global',
                  replay_sampling='with_replacement',
                  normalize_states=cfg.get('normalize_states', True),
                  normalization_epsilon=.001, source='YangRui2015/RIQL/IQL.py',
                  source_commit='cc07d81201e4cd44415560523fcd719f57bbf12c',
                  implementation='iql_official_deterministic')
    for key in ('actor_lr', 'critic_lr', 'value_lr'):
        result.setdefault(key, result['learning_rate'])
    return result


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, output_dim))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TwinQ(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden):
        super().__init__()
        self.q1 = MLP(obs_dim + action_dim, 1, hidden)
        self.q2 = MLP(obs_dim + action_dim, 1, hidden)

    def both(self, obs, actions):
        x = torch.cat((obs, actions), dim=-1)
        return self.q1(x), self.q2(x)

    def forward(self, obs, actions):
        return torch.minimum(*self.both(obs, actions))


class Value(nn.Module):
    def __init__(self, obs_dim, hidden):
        super().__init__()
        self.v = MLP(obs_dim, 1, hidden)

    def forward(self, obs):
        return self.v(obs)


class OfficialIQL(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device='cpu'):
        cfg = official_iql_config(cfg)
        super().__init__(obs_dim, action_dim, cfg, device)
        if cfg['hidden_layers'] != 2:
            raise ValueError('Official IQL uses two hidden layers')
        h = cfg['hidden_dim']
        # RIQL authors construct twin Q, V, then deterministic actor.
        self.critic = TwinQ(obs_dim, action_dim, h)
        self.value = Value(obs_dim, h)
        self.actor = DeterministicPolicy(obs_dim, action_dim, h)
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
            target_q = self.target_critic(s, a)
        advantage = target_q - self.value(s)
        v_loss = (torch.where(advantage < 0, 1-self.cfg['expectile'], self.cfg['expectile'])
                  * advantage.square()).mean()
        self.optimizers['value'].zero_grad(set_to_none=True)
        v_loss.backward()
        self.optimizers['value'].step()
        target = r + (1-done) * self.cfg['discount'] * next_v
        q1, q2 = self.critic.both(s, a)
        q_loss = ((q1-target).square().mean() + (q2-target).square().mean()) / 2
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
