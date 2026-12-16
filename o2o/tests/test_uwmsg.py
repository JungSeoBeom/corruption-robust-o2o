import copy
import unittest

import torch

from algorithms.uwmsg import UWMSG, uncertainty_weights


class TestUWMSG(unittest.TestCase):
    def test_weight_uses_detached_sample_std_and_clipping(self):
        q = torch.tensor([[0., 0., 0.], [0., 4., 100.]], requires_grad=True)
        cfg = dict(uncertainty_basic=0., uncertainty_ratio=.5,
                   uncertainty_min=1., uncertainty_max=10.)
        weight = uncertainty_weights(q, cfg)
        expected = torch.tensor([1., 1 / (2 ** .5), .1])
        torch.testing.assert_close(weight, expected)
        self.assertFalse(weight.requires_grad)

    def test_update_and_checkpoint_roundtrip(self):
        torch.manual_seed(1)
        cfg = dict(hidden_dim=8, num_critics=3)
        learner = UWMSG(3, 2, cfg)
        batch = dict(observations=torch.randn(5, 3), actions=torch.randn(5, 2).tanh(),
                     next_observations=torch.randn(5, 3), rewards=torch.randn(5, 1),
                     terminals=torch.zeros(5, 1))
        result = learner.update(batch)
        self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in result.values()))
        self.assertLessEqual(result['weight_min'], result['weight_mean'])
        self.assertLessEqual(result['weight_mean'], result['weight_max'])
        self.assertTrue(0 <= result['weight_downweighted_fraction'] <= 1)
        self.assertEqual(learner.updates, 1)
        restored = UWMSG(3, 2, cfg)
        restored.restore(copy.deepcopy(learner.checkpoint()))
        for left, right in zip(learner.state_dict().values(), restored.state_dict().values()):
            torch.testing.assert_close(left, right)
        self.assertEqual(restored.updates, 1)


if __name__ == '__main__':
    unittest.main()
