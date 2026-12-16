import math
import unittest

import numpy as np
import torch
from torch.distributions import Normal

from algorithms.replay_schemes import ActorLikelihoodReplay, LinearReplaySampler, sac_action_log_prob
from algorithms.riql_sac import RIQLSAC
from replay import Replay


def transition(observation, action=0.):
    return dict(observations=[observation], actions=[action], rewards=[0.],
                next_observations=[observation], terminals=[0.])


def zero_policy():
    agent = RIQLSAC(1, 1, dict(hidden_dim=4, hidden_layers=1))
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.zero_()
    return agent


class ReplaySchemesTests(unittest.TestCase):
    def test_linear_decay_batch_counts(self):
        off, on = Replay(3, 1, 1, seed=1), Replay(3, 1, 1, seed=2)
        off.add(transition(0))
        on.add(transition(1))
        sampler = LinearReplaySampler(off, on, 500_000)
        self.assertAlmostEqual(sampler.ratio(5001), .494999)
        self.assertEqual(sampler.sample(256, 5001)['_offline'].sum().item(), 126)
        self.assertEqual(sampler.sample(256, 500_000)['_offline'].sum().item(), 0)
        self.assertEqual(sampler.sample(256, 600_000)['_offline'].sum().item(), 0)

    def test_squashed_log_density_and_action_clipping(self):
        agent = zero_policy()
        a = torch.tensor([[0.2], [1.], [-2.]])
        actual = sac_action_log_prob(agent, torch.zeros(3, 1), a)
        clipped = a.clamp(-1 + 1e-6, 1 - 1e-6)
        raw = torch.atanh(clipped)
        expected = (Normal(0., 1.).log_prob(raw) - torch.log(1 - clipped.square())).sum(-1)
        torch.testing.assert_close(actual, expected, atol=.02, rtol=.002)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertAlmostEqual(actual[0].item(), Normal(0., 1.).log_prob(torch.atanh(torch.tensor(.2))).item() - math.log(.96), places=5)

    def test_priority_sampling_including_new_transitions_and_refresh(self):
        agent = zero_policy()
        replay = Replay(4, 1, 1)
        replay.add(transition(0, .0))
        replay.add(transition(1, .9))
        sampler = ActorLikelihoodReplay(replay, offline_size=1, seed=123, refresh_interval=1000)
        self.assertTrue(sampler.maybe_refresh(agent, 5001))
        self.assertFalse(sampler.maybe_refresh(agent, 5002))
        weights = np.diff(np.r_[0., sampler.cdf])
        expected_score = sac_action_log_prob(agent, torch.tensor([[0.], [1.]]), torch.tensor([[0.], [.9]]))
        np.testing.assert_allclose(weights, np.exp(expected_score.numpy() / 5), rtol=1e-6)
        sampler.add(transition(2, 2.))
        batch = sampler.sample(50_000)
        counts = np.bincount(batch['observations'].numpy().astype(int).ravel(), minlength=3) / 50_000
        expected = np.r_[weights, 1.] / (weights.sum() + 1.)
        np.testing.assert_allclose(counts, expected, atol=.008)
        self.assertAlmostEqual(sampler.diagnostics()['priority_ess'], (weights.sum() + 1) ** 2 / (np.square(weights).sum() + 1), places=5)
        self.assertTrue(sampler.maybe_refresh(agent, 6000))
        self.assertEqual(sampler.scored_size, 3)
        self.assertAlmostEqual(sampler.diagnostics()['priority_action_clipped_fraction'], 1/3)
        sampler.add(transition(3))
        with self.assertRaises(ValueError):
            sampler.add(transition(4))


if __name__ == '__main__':
    unittest.main()
