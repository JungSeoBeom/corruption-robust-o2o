"""Check deterministic official RIQL to online actor and critic transfer."""
import unittest
import numpy as np
import torch
from torch import nn

from algorithms.iql import EnsembleQ
from run_official_riql_online import OfficialRIQLSAC, OfficialRIQLTD3, convert_official_model


class OfficialHandoffTests(unittest.TestCase):
    def test_actor_q_target_and_updates(self):
        torch.manual_seed(918)
        torch.set_num_threads(1)
        actor = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 16),
                              nn.ReLU(), nn.Linear(16, 2), nn.Tanh())
        critic = EnsembleQ(3, 2, 16, 2, 5)
        target = EnsembleQ(3, 2, 16, 2, 5)
        state = {f'actor.net.net.{key}': value for key, value in actor.state_dict().items()}
        state.update({f'critic.{key}': value for key, value in critic.state_dict().items()})
        state.update({f'target_critic.{key}': value for key, value in target.state_dict().items()})
        batch = dict(observations=torch.randn(8, 3), actions=torch.rand(8, 2)*2-1,
                     next_observations=torch.randn(8, 3), rewards=torch.randn(8, 1),
                     terminals=torch.zeros(8, 1))
        cfg = dict(hidden_dim=16, hidden_layers=2, num_critics=5)
        for cls in (OfficialRIQLSAC, OfficialRIQLTD3):
            with self.subTest(cls=cls):
                agent = cls(3, 2, cfg)
                agent.load_riql(state)
                expected = actor(batch['observations']).detach().numpy()
                np.testing.assert_allclose(agent.act(batch['observations'].numpy(), evaluate=True),
                                           expected, atol=1e-7, rtol=1e-6)
                for name, original in (('critic', critic), ('target_critic', target)):
                    torch.testing.assert_close(getattr(agent, name)(batch['observations'], batch['actions']),
                                               original(batch['observations'], batch['actions'])[:2])
                if cls is OfficialRIQLSAC:
                    self.assertTrue(torch.equal(agent.actor.log_std, torch.zeros(2)))
                result = agent.update(batch)
                self.assertTrue(all(np.isfinite(value) for value in result.values()))

    def test_rejects_unknown_actor_layout(self):
        with self.assertRaises(ValueError):
            convert_official_model({'actor.net.0.weight': torch.ones(3, 3)})


if __name__ == '__main__':
    unittest.main()
