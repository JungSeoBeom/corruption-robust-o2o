import copy
import unittest
import numpy as np
import torch
from algorithms.iql import RIQL, RPEX
from corruption import Corruption
from replay import Replay, sample_mixture


def arrays(n=12):
    rng = np.random.default_rng(4)
    return dict(observations=rng.normal(size=(n, 3)).astype('float32'),
                actions=rng.normal(size=(n, 2)).astype('float32'),
                rewards=rng.normal(size=(n, 1)).astype('float32'),
                next_observations=rng.normal(size=(n, 3)).astype('float32'),
                terminals=np.zeros((n, 1), 'float32'))


def agent(weighted=False, cls=RIQL):
    torch.manual_seed(2)
    return cls(3, 2, dict(hidden_dim=8, num_critics=2, offline_steps=5,
                         near_policy_weighting=weighted))


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_proximity_boosts_near_offline_and_keeps_online_one(self):
        learner = agent(True)
        learner.begin_online()
        batch = {k: torch.from_numpy(v[:4]) for k, v in arrays().items()}
        with torch.no_grad():
            dist = learner.actor(batch['observations']).base_dist
            batch['actions'] = dist.loc.clone()
            batch['actions'][1] += 10 * dist.scale[1]
            batch['actions'][3] += 20 * dist.scale[3]
        batch['_offline'] = torch.tensor([1., 1., 0., 0.])
        weights = learner.sample_weights(batch)
        self.assertGreater(weights[0].item(), 1)
        self.assertLess(weights[1].item(), 1)
        torch.testing.assert_close(weights[2:], torch.ones(2))
        self.assertAlmostEqual(weights[:2].mean().item(), 1, places=6)
        self.assertFalse(weights.requires_grad)

    def test_weighted_flag_has_no_effect_on_offline_pretraining(self):
        unweighted, weighted = agent(), agent(True)
        batch = {k: torch.from_numpy(v) for k, v in arrays().items()}
        unweighted.update(batch)
        weighted.update(batch)
        for key, value in unweighted.state_dict().items():
            torch.testing.assert_close(value, weighted.state_dict()[key], rtol=0, atol=0)

    def test_online_only_batches_are_unweighted(self):
        unweighted, weighted = agent(), agent(True)
        unweighted.begin_online()
        weighted.begin_online()
        batch = {k: torch.from_numpy(v) for k, v in arrays().items()}
        batch['_offline'] = torch.zeros(12)
        unweighted.update(batch)
        weighted.update(batch)
        for key, value in unweighted.state_dict().items():
            torch.testing.assert_close(value, weighted.state_dict()[key], rtol=0, atol=0)

    def test_bad_weights_are_rejected(self):
        learner = agent(True)
        learner.begin_online()
        batch = {k: torch.from_numpy(v) for k, v in arrays().items()}
        with self.assertRaises(ValueError):
            learner.update(batch)
        batch['_offline'] = torch.ones(12)
        for bad in (torch.full((12,), float('nan')), torch.zeros(12), -torch.ones(12), torch.ones(3)):
            batch['weights'] = bad
            with self.assertRaises(ValueError):
                learner.update(batch)

    def test_rpex_handoff_preserves_frozen_actor_and_changes_online_actor(self):
        learner = agent(cls=RPEX)
        batch = {k: torch.from_numpy(v) for k, v in arrays().items()}
        learner.update(batch)
        pretrained = copy.deepcopy(learner.actor.state_dict())
        learner.begin_online()
        for key, value in pretrained.items():
            torch.testing.assert_close(value, learner.offline_actor.state_dict()[key])
        self.assertTrue(any(not torch.equal(v, learner.actor.state_dict()[k]) for k, v in pretrained.items()))
        loss = learner.update(batch)
        self.assertTrue(all(np.isfinite(v) for v in loss.values()))
        self.assertTrue(np.isfinite(learner.act(np.zeros(3, 'float32'))).all())

    def test_replay_mixture_and_fifo(self):
        data = arrays()
        offline = Replay(12, 3, 2, arrays=data)
        online = Replay(2, 3, 2)
        for reward in (1., 2., 3.):
            transition = {k: v[0].copy() for k, v in data.items()}
            transition['rewards'] = [reward]
            online.add(transition)
        self.assertEqual(len(online), 2)
        self.assertEqual(set(online.data['rewards'][:, 0]), {2., 3.})
        for ratio, count in ((0, 0), (.3, 3), (1, 10)):
            batch = sample_mixture(offline, online, 10, ratio)
            self.assertEqual(batch['_offline'].sum().item(), count)
            self.assertEqual(len(batch['actions']), 10)
        with self.assertRaises(ValueError):
            sample_mixture(offline, online, 0, .5)

    def test_offline_corruption_is_reproducible_and_input_is_preserved(self):
        data = arrays(100)
        original = {k: v.copy() for k, v in data.items()}
        a = Corruption(data, kind='random', target='rewards', seed=1, online_rate=0)
        b = Corruption(data, kind='random', target='rewards', seed=1, online_rate=0)
        corrupted, other = a.offline(data), b.offline(data)
        self.assertGreater(a.offline_changed, 0)
        for key in data:
            np.testing.assert_array_equal(data[key], original[key])
            np.testing.assert_array_equal(corrupted[key], other[key])
            if key != 'rewards':
                np.testing.assert_array_equal(corrupted[key], data[key])


if __name__ == '__main__':
    unittest.main()
