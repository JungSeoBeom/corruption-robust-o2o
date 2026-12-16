import copy
import unittest

import numpy as np
import torch

from algorithms.iql_standard import IQL


class StandardIQLTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.cfg = dict(hidden_dim=8, hidden_layers=2, offline_steps=10,
                        actor_lr=0., critic_lr=0., value_lr=0.)
        self.agent = IQL(3, 2, self.cfg)
        self.batch = dict(observations=torch.randn(6, 3), actions=torch.randn(6, 2),
                          next_observations=torch.randn(6, 3), rewards=torch.randn(6, 1),
                          terminals=torch.tensor([[0.], [1.], [0.], [0.], [1.], [0.]]))

    def test_reference_losses(self):
        agent, batch = self.agent, self.batch
        self.assertFalse(agent.cfg['normalize_states'])
        s, a, ns = (batch[k] for k in ('observations', 'actions', 'next_observations'))
        with torch.no_grad():
            q1, q2 = agent.target_critic(s, a)
            advantage = torch.minimum(q1, q2) - agent.value(s)
            expected_v = (torch.where(advantage > 0, .7, .3) * advantage.square()).mean()
            target = batch['rewards'].reshape(-1) + .99 * (1 - batch['terminals'].reshape(-1)) * agent.value(ns)
            q1, q2 = agent.critic(s, a)
            expected_q = ((q1 - target).square() + (q2 - target).square()).mean()
            expected_actor = -(torch.exp(3 * advantage).clamp(max=100) * agent.actor(s).log_prob(a)).mean()
        losses = agent.update(batch)
        self.assertAlmostEqual(losses['value_loss'], expected_v.item(), places=6)
        self.assertAlmostEqual(losses['critic_loss'], expected_q.item(), places=6)
        self.assertAlmostEqual(losses['actor_loss'], expected_actor.item(), places=6)

    def test_online_preserves_optimizer_and_checkpoint_state(self):
        agent = IQL(3, 2, {**self.cfg, 'actor_lr': .001, 'critic_lr': .001, 'value_lr': .001})
        agent.update(self.batch)
        state = copy.deepcopy(agent.checkpoint())
        agent.begin_online()
        actor_parameter = next(agent.actor.parameters())
        self.assertEqual(agent.optimizers['actor'].state[actor_parameter]['step'].item(), 1)
        restored = IQL(3, 2, {**self.cfg, 'actor_lr': .001, 'critic_lr': .001, 'value_lr': .001})
        restored.restore(state)
        restored.begin_online()
        restored.update(self.batch)
        agent.update(self.batch)
        for actual, expected in zip(restored.parameters(), agent.parameters()):
            self.assertTrue(torch.equal(actual, expected))
        action = restored.act(np.zeros(3, dtype=np.float32))
        self.assertTrue(np.all(np.abs(action) <= 1))

    def test_actor_and_critic_use_new_value(self):
        agent = IQL(3, 2, {**self.cfg, 'value_lr': .01})
        reference = copy.deepcopy(agent)
        b = self.batch
        s, a, ns = (b[k] for k in ('observations', 'actions', 'next_observations'))
        with torch.no_grad():
            q1, q2 = reference.target_critic(s, a)
            target_q = torch.minimum(q1, q2)
        delta = target_q - reference.value(s)
        loss = (torch.where(delta > 0, .7, .3) * delta.square()).mean()
        reference.optimizers['value'].zero_grad(set_to_none=True)
        loss.backward()
        reference.optimizers['value'].step()
        with torch.no_grad():
            advantage = target_q - reference.value(s)
            actor = -(torch.exp(3 * advantage).clamp(max=100) * reference.actor(s).log_prob(a)).mean()
            target = b['rewards'].reshape(-1) + .99 * (1 - b['terminals'].reshape(-1)) * reference.value(ns)
            q1, q2 = reference.critic(s, a)
            critic = ((q1 - target).square() + (q2 - target).square()).mean()
        losses = agent.update(b)
        self.assertAlmostEqual(losses['actor_loss'], actor.item(), places=6)
        self.assertAlmostEqual(losses['critic_loss'], critic.item(), places=6)


if __name__ == '__main__':
    unittest.main()
