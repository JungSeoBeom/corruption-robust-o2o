import copy
import unittest

import numpy as np
import torch
from torch.distributions import Categorical

from algorithms.pex import PEX


class PEXTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.agent = PEX(4, 2, dict(hidden_dim=8, hidden_layers=2, offline_steps=20, seed=4))
        self.batch = dict(observations=torch.randn(9, 4), actions=torch.randn(9, 2),
                          next_observations=torch.randn(9, 4), rewards=torch.randn(9),
                          terminals=torch.randint(0, 2, (9,)).float())

    def test_offline_update_matches_source_equations(self):
        agent = self.agent
        clone = copy.deepcopy(agent)
        s, a, ns = (self.batch[k] for k in ('observations', 'actions', 'next_observations'))
        r, d = (self.batch[k] for k in ('rewards', 'terminals'))
        with torch.no_grad():
            target_q = torch.minimum(*clone.target_critic(s, a))
            next_v = clone.value(ns)
        adv = target_q - clone.value(s)
        v_loss = (torch.where(adv > 0, .7, .3) * adv.square()).mean()
        clone.optimizers['value'].zero_grad(); v_loss.backward(); clone.optimizers['value'].step()
        targets = r + .99 * (1 - d) * next_v
        q1, q2 = clone.critic(s, a)
        q_loss = ((q1 - targets).square().mean() + (q2 - targets).square().mean()) / 2
        clone.optimizers['critic'].zero_grad(); q_loss.backward(); clone.optimizers['critic'].step()
        with torch.no_grad():
            for target, source in zip(clone.target_critic.parameters(), clone.critic.parameters()):
                target.mul_(.995).add_(source, alpha=.005)
        loss = -(torch.exp(10 * adv.detach()).clamp(max=100) * clone.actor(s).log_prob(a)).mean()
        clone.optimizers['actor'].zero_grad(); loss.backward(); clone.optimizers['actor'].step()
        agent.update(self.batch)
        for name, value in clone.state_dict().items():
            torch.testing.assert_close(agent.state_dict()[name], value)

    def test_online_policy_and_checkpoint(self):
        before = copy.deepcopy(self.agent.actor.state_dict())
        self.agent.begin_online()
        for k, value in before.items():
            torch.testing.assert_close(self.agent.offline_actor.state_dict()[k], value)
        self.assertTrue(any(not torch.equal(self.agent.actor.state_dict()[k], value) for k, value in before.items()))
        obs = self.batch['observations']
        torch.manual_seed(33)
        a1 = self.agent.offline_actor.act(obs, deterministic=True)
        a2 = self.agent.actor(obs).sample()
        logits = torch.stack((torch.minimum(*self.agent.critic(obs, a1)),
                              torch.minimum(*self.agent.critic(obs, a2))), -1) * 10.
        choice = Categorical(logits=logits).sample().unsqueeze(-1)
        expected = (1 - choice) * a1 + choice * a2
        torch.manual_seed(33)
        torch.testing.assert_close(self.agent.expansion_action(obs), expected)
        self.agent.update(self.batch)
        for k, value in before.items():
            torch.testing.assert_close(self.agent.offline_actor.state_dict()[k], value)
        state = self.agent.checkpoint()
        restored = PEX(4, 2, dict(hidden_dim=8, hidden_layers=2, offline_steps=20, seed=4))
        restored.restore(state)
        self.assertEqual(restored.phase, 'online')
        for name, value in self.agent.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value)
        self.assertTrue(np.isfinite(restored.act(np.zeros(4, dtype=np.float32), evaluate=True)).all())


if __name__ == '__main__':
    unittest.main()
