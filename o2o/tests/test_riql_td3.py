"""TD3 handoff, delayed updates, checkpoint continuity, and official-source parity."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from algorithms.iql import RIQL
from algorithms.iql_standard import IQL
from algorithms.riql_td3 import RIQLTD3, SOURCE_COMMIT


def official_namespace():
    root = Path(__file__).resolve().parents[1] / 'reference' / 'td3'
    manifest = json.loads((root / 'SOURCE.json').read_text())
    assert manifest['commit'] == SOURCE_COMMIT
    for file in manifest['files']:
        data = (root / file['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == file['sha256']
        blob = b'blob ' + str(len(data)).encode() + b'\0' + data
        assert hashlib.sha1(blob).hexdigest() == file['git_blob_sha']
    tree = ast.parse((root / 'TD3.py').read_text())
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    assert {node.name for node in classes} == {'Actor', 'Critic', 'TD3'}
    namespace = dict(copy=copy, np=np, torch=torch, nn=nn, F=F, device=torch.device('cpu'))
    exec(compile(ast.Module(body=classes, type_ignores=[]), 'official/TD3.py', 'exec'), namespace)
    return namespace


class RIQLTD3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.cfg = dict(hidden_dim=16, hidden_layers=2, num_critics=5)
        generator = torch.Generator().manual_seed(702)
        self.batch = dict(observations=torch.randn(11, 3, generator=generator),
                          actions=torch.randn(11, 2, generator=generator).clamp(-1, 1),
                          next_observations=torch.randn(11, 3, generator=generator),
                          rewards=torch.randn(11, 1, generator=generator),
                          terminals=torch.tensor([0., 1., 0., 0., 1., 0., 1., 0., 0., 1., 0.])[:, None])

    def assert_state_equal(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for key in first:
            torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)

    def test_riql_handoff_preserves_mean_and_first_two_q_targets(self):
        source = RIQL(3, 2, self.cfg)
        with torch.no_grad():
            source.actor.log_std.fill_(1.5)
            for parameter in source.target_critic.parameters():
                parameter.add_(.1)
        learner = RIQLTD3(3, 2, source.cfg)
        learner.update(self.batch)
        self.assertTrue(learner.optimizers['critic'].state)
        learner.load_riql(source.state_dict())
        obs, action = self.batch['observations'], self.batch['actions']
        np.testing.assert_array_equal(source.act(obs.numpy(), evaluate=True),
                                      learner.act(obs.numpy(), evaluate=True))
        self.assert_state_equal(learner.actor.state_dict(), learner.actor_target.state_dict())
        for name in ('critic', 'target_critic'):
            torch.testing.assert_close(getattr(learner, name)(obs, action), getattr(source, name)(obs, action)[:2])
        self.assertEqual(learner.updates, 0)
        self.assertEqual(learner.cfg['pretrained_num_critics'], 5)
        self.assertEqual(learner.cfg['source_commit'], SOURCE_COMMIT)
        self.assertEqual(learner.cfg['pretrained_source_commit'], source.cfg['source_commit'])
        self.assertEqual(learner.cfg['implementation'], 'sfujim_td3_riql_iql_finetuning')
        self.assertEqual(set(learner.optimizers), {'actor', 'critic'})
        self.assertTrue(all(not optimizer.state for optimizer in learner.optimizers.values()))
        self.assertFalse(any('log_std' in name or 'alpha' in name or 'value' in name
                             for name in learner.state_dict()))
        self.assertTrue(all(not parameter.requires_grad for parameter in learner.actor_target.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in learner.target_critic.parameters()))

    def test_iql_handoff_preserves_mean_and_both_q_targets(self):
        source = IQL(3, 2, self.cfg)
        with torch.no_grad():
            for parameter in source.target_critic.parameters():
                parameter.add_(.15)
        learner = RIQLTD3(3, 2, self.cfg)
        learner.load_iql(source.state_dict())
        obs, action = self.batch['observations'], self.batch['actions']
        np.testing.assert_array_equal(source.act(obs.numpy(), evaluate=True),
                                      learner.act(obs.numpy(), evaluate=True))
        self.assert_state_equal(learner.actor.state_dict(), learner.actor_target.state_dict())
        for name in ('critic', 'target_critic'):
            torch.testing.assert_close(getattr(learner, name)(obs, action),
                                       torch.stack(getattr(source, name)(obs, action)))

    def test_actor_and_both_targets_update_only_on_delayed_steps(self):
        learner = RIQLTD3(3, 2, self.cfg)
        actor = copy.deepcopy(learner.actor.state_dict())
        actor_target = copy.deepcopy(learner.actor_target.state_dict())
        critic_target = copy.deepcopy(learner.target_critic.state_dict())
        critic = copy.deepcopy(learner.critic.state_dict())
        metrics = learner.update(self.batch)
        self.assertEqual(metrics['actor_updated'], 0.)
        self.assertEqual(metrics['actor_loss'], 0.)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assert_state_equal(actor, learner.actor.state_dict())
        self.assert_state_equal(actor_target, learner.actor_target.state_dict())
        self.assert_state_equal(critic_target, learner.target_critic.state_dict())
        self.assertTrue(any(not torch.equal(value, learner.critic.state_dict()[key])
                            for key, value in critic.items()))
        metrics = learner.update(self.batch)
        self.assertEqual(metrics['actor_updated'], 1.)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assertTrue(any(not torch.equal(value, learner.actor.state_dict()[key])
                            for key, value in actor.items()))
        for old, module in ((actor_target, learner.actor_target), (critic_target, learner.target_critic)):
            self.assertTrue(any(not torch.equal(value, module.state_dict()[key]) for key, value in old.items()))
        metrics = learner.update(self.batch)
        self.assertEqual((metrics['actor_updated'], metrics['actor_loss']), (0., 0.))

    def test_target_noise_is_clipped_and_terminals_mask_bootstrapping(self):
        learner = RIQLTD3(3, 2, {**self.cfg, 'policy_noise': 20., 'noise_clip': .15})
        captured = []
        hook = learner.target_critic.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[1].clone()))
        with torch.no_grad():
            learner.actor_target.mean_linear.bias.copy_(torch.tensor([5., -5.]))
            torch.manual_seed(32)
            noise = (torch.randn_like(self.batch['actions']) * 20).clamp(-.15, .15)
            action = (learner.actor_target(self.batch['next_observations']) + noise).clamp(-1, 1)
            q = learner.target_critic(self.batch['next_observations'], action).min(0).values
            target = self.batch['rewards'].flatten() + .99 * (1 - self.batch['terminals'].flatten()) * q
            expected_loss = (learner.critic(self.batch['observations'], self.batch['actions']) - target).square().mean(1).sum()
        captured.clear()
        torch.manual_seed(32)
        metrics = learner.update(self.batch)
        hook.remove()
        torch.testing.assert_close(captured[0], action, atol=0, rtol=0)
        self.assertTrue(((captured[0] >= -1) & (captured[0] <= 1)).all())
        self.assertAlmostEqual(metrics['critic_loss'], expected_loss.item(), places=6)

    def test_eval_is_deterministic_and_exploration_is_separate_and_bounded(self):
        learner = RIQLTD3(3, 2, {**self.cfg, 'exploration_noise': 5.})
        obs = self.batch['observations'].numpy()
        np.random.seed(41)
        expected_state = np.random.get_state()
        mean = learner.act(obs, evaluate=True)
        actual_state = np.random.get_state()
        np.testing.assert_array_equal(expected_state[1], actual_state[1])
        self.assertEqual(expected_state[2:], actual_state[2:])
        expected = np.clip(mean + np.random.normal(0., 5., size=mean.shape), -1, 1).astype(np.float32)
        np.random.set_state(expected_state)
        actual = learner.act(obs, evaluate=False)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(learner.act(obs, evaluate=True), mean)
        self.assertTrue(((actual >= -1) & (actual <= 1)).all())
        self.assertTrue(np.any(actual != mean))

    def test_checkpoint_preserves_odd_delay_counter_targets_and_optimizers(self):
        source = RIQL(3, 2, self.cfg)
        learner = RIQLTD3(3, 2, source.cfg)
        learner.load_riql(source.state_dict())
        learner.begin_online()
        learner.update(self.batch)
        packet = copy.deepcopy(learner.checkpoint())
        restored = RIQLTD3(3, 2, packet['cfg'])
        restored.restore(packet)
        self.assertEqual(restored.updates, 1)
        self.assertEqual(restored.phase, 'online')
        self.assertEqual(restored.cfg['pretrained_num_critics'], 5)
        self.assertEqual(restored.cfg['pretrained_source_commit'], source.cfg['source_commit'])
        self.assert_state_equal(learner.state_dict(), restored.state_dict())
        torch.manual_seed(54)
        expected_metrics = learner.update(self.batch)
        torch.manual_seed(54)
        actual_metrics = restored.update(self.batch)
        self.assertEqual(actual_metrics, expected_metrics)
        self.assertEqual(actual_metrics['actor_updated'], 1.)
        self.assert_state_equal(learner.state_dict(), restored.state_dict())
        with self.assertRaisesRegex(ValueError, 'policy_freq'):
            RIQLTD3(3, 2, {**packet['cfg'], 'policy_freq': 3}).restore(packet)

    def test_rejects_invalid_config_and_incompatible_handoff(self):
        for settings in ({'policy_freq': 0}, {'policy_freq': True}, {'policy_freq': 1.5},
                         {'policy_noise': float('nan')}, {'noise_clip': float('inf')},
                         {'exploration_noise': -.1}, {'actor_lr': 0}, {'critic_lr': -1},
                         {'target_update_rate': 1.1}, {'discount': -.1}, {'batch_size': 0}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                RIQLTD3(3, 2, {**self.cfg, **settings})
        model = RIQL(3, 2, self.cfg).state_dict()
        del model['critic.critic.0.weight']
        with self.assertRaisesRegex(ValueError, 'checkpoint fields'):
            RIQLTD3(3, 2, self.cfg).load_riql(model)
        source = RIQL(3, 2, {**self.cfg, 'num_critics': 1})
        with self.assertRaisesRegex(ValueError, 'twin TD3'):
            RIQLTD3(3, 2, self.cfg).load_riql(source.state_dict())

    def test_updates_and_gradients_match_pinned_official_td3(self):
        reference = official_namespace()['TD3'](3, 2, 1.)
        learner = RIQLTD3(3, 2, dict(hidden_dim=256, hidden_layers=2))
        with torch.no_grad():
            # Distinct targets make an accidental online-network backup visible.
            for parameter in learner.target_critic.parameters():
                parameter.add_(.03)
            for parameter in learner.actor_target.parameters():
                parameter.add_(.01)

        def actor_pairs(local, upstream):
            for ours, theirs in ((local.net[0], upstream.l1), (local.net[2], upstream.l2),
                                 (local.mean_linear, upstream.l3)):
                yield ours.weight, theirs.weight
                yield ours.bias, theirs.bias

        def critic_pairs(local, upstream):
            for member, names in enumerate((('l1', 'l2', 'l3'), ('l4', 'l5', 'l6'))):
                for layer, name in zip(local.critic[::2], names):
                    target = getattr(upstream, name)
                    yield layer.weight, target.weight, member, 'weight'
                    yield layer.bias, target.bias, member, 'bias'

        def convert(tensor, member, field):
            return tensor[member].T if field == 'weight' else tensor[member, 0]

        with torch.no_grad():
            for local, upstream in ((learner.actor, reference.actor), (learner.actor_target, reference.actor_target)):
                for ours, theirs in actor_pairs(local, upstream):
                    theirs.copy_(ours)
            for local, upstream in ((learner.critic, reference.critic), (learner.target_critic, reference.critic_target)):
                for ours, theirs, member, field in critic_pairs(local, upstream):
                    theirs.copy_(convert(ours, member, field))

        class FixedReplay:
            def sample(inner, batch_size):
                batch = self.batch
                return (batch['observations'], batch['actions'], batch['next_observations'],
                        batch['rewards'], 1 - batch['terminals'])

        for step in range(1, 7):
            torch.manual_seed(80 + step)
            metrics = learner.update(self.batch)
            torch.manual_seed(80 + step)
            reference.train(FixedReplay(), 11)
            self.assertEqual(learner.updates, reference.total_it)
            self.assertEqual(metrics['actor_updated'], float(step % 2 == 0))
            for local, upstream in ((learner.actor, reference.actor), (learner.actor_target, reference.actor_target)):
                for ours, theirs in actor_pairs(local, upstream):
                    torch.testing.assert_close(ours, theirs, atol=2e-6, rtol=2e-5)
                    if ours.grad is not None or theirs.grad is not None:
                        torch.testing.assert_close(ours.grad, theirs.grad, atol=2e-5, rtol=2e-5)
            for local, upstream in ((learner.critic, reference.critic), (learner.target_critic, reference.critic_target)):
                for ours, theirs, member, field in critic_pairs(local, upstream):
                    torch.testing.assert_close(convert(ours, member, field), theirs, atol=2e-6, rtol=2e-5)
                    if ours.grad is not None or theirs.grad is not None:
                        torch.testing.assert_close(convert(ours.grad, member, field), theirs.grad,
                                                   atol=2e-5, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
