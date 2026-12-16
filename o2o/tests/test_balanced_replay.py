import unittest

import numpy as np
import torch

from algorithms.balanced_replay import BalancedReplay, SumTree
from replay import Replay


def transition(value):
    return dict(observations=np.array([value], np.float32),
                actions=np.array([value / 10], np.float32),
                rewards=np.array([value], np.float32),
                next_observations=np.array([value + 1], np.float32),
                terminals=np.array([0], np.float32))


def make_replay(capacity, start, count):
    replay = Replay(capacity, 1, 1, seed=31)
    for value in range(start, start + count):
        replay.add(transition(value))
    return replay


class BalancedReplayTest(unittest.TestCase):
    def test_tree_distribution_and_duplicate_last_write(self):
        tree = SumTree(5)
        tree.update([0, 1, 2, 3, 4], [1, 1, 1, 1, 1])
        tree.update([1, 3, 1], [50, 3, 2])
        np.testing.assert_allclose(tree.tree[tree.base:tree.base + 5], [1, 2, 1, 3, 1])
        self.assertEqual(tree.tree[1], 8)
        draws = tree.sample(80000, np.random.default_rng(1))
        np.testing.assert_allclose(np.bincount(draws, minlength=5) / 80000,
                                   np.array([1, 2, 1, 3, 1]) / 8, atol=.002)

    def test_initial_balance_ratio_update_and_online_ring(self):
        torch.manual_seed(5)
        off = make_replay(10, 0, 10)
        on = make_replay(5, 100, 5)
        replay = BalancedReplay(off, on, warmup_steps=5, seed=1)
        self.assertAlmostEqual(replay.initial_online_priority, 6.)
        batch = replay.sample(4000)
        self.assertAlmostEqual(batch['_offline'].mean().item(), .25, places=3)
        for source, obs in zip(batch['_offline'].numpy(), batch['observations'].numpy().ravel()):
            self.assertEqual(bool(source), obs < 100)
        parameters = [value.detach().clone() for value in replay.weight_net.parameters()]
        diagnostics = replay.update(batch)
        self.assertTrue(any(not torch.equal(old, new) for old, new in
                            zip(parameters, replay.weight_net.parameters())))
        self.assertTrue(all(np.isfinite(x) for x in diagnostics.values()))
        self.assertAlmostEqual(diagnostics['offline_sample_fraction'], .25, places=3)
        self.assertGreater(replay.priorities.tree[1], 0)
        replay.add(transition(200))
        self.assertEqual(on.data['observations'][0, 0], 200)
        self.assertEqual(replay.priorities.tree[replay.priorities.base + 10], replay.max_priority)
        batch = replay.sample(256)
        self.assertEqual(batch['observations'].shape, (256, 1))
        self.assertTrue(torch.isfinite(batch['observations']).all())
        replay.update(batch)

    def test_zero_warmup_and_no_online_sample(self):
        replay = BalancedReplay(make_replay(3, 0, 3), make_replay(2, 20, 0), warmup_steps=0)
        with self.assertRaises(ValueError):
            replay.sample(10)
        replay.add(transition(20))
        self.assertAlmostEqual(replay.sample(400)['_offline'].mean().item(), .25, places=2)


if __name__ == '__main__':
    unittest.main()
