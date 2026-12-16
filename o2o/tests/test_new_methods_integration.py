"""End-to-end checks of the new algorithms and their replay protocols."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train
from test_train import TinyEnv


class NewMethodsIntegrationTests(unittest.TestCase):
    def test_pex_default_batch_size(self):
        args = train.parser().parse_args(['--method', 'pex', '--dataset', 'halfcheetah-medium-replay-v2', '--dry-run'])
        cfg, _, _ = train.prepare(args)
        self.assertEqual(cfg['batch_size'], 256)

    def test_offline_checkpoint_online_replay(self):
        for method in ('iql', 'pex', 'uwmsg'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                states = np.arange(16, dtype=np.float32).reshape(8, 2)
                arrays = dict(observations=states, next_observations=states + 1,
                              actions=np.zeros((8, 1), np.float32), rewards=np.ones((8, 1), np.float32),
                              terminals=np.zeros((8, 1), np.float32))
                raw = train.datasets.Dataset(arrays, np.zeros(8, bool),
                    dict(dataset_id='tiny-v0', backend='legacy', env_id='Tiny-v0'))
                env, eval_env = TinyEnv(), TinyEnv()
                agents, replays = [], []
                learner = getattr(train, method.upper())
                replay_class = train.Replay

                class RecordingLearner(learner):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.online_batches = []
                        self.before_online = None
                        agents.append(self)

                    def begin_online(self):
                        self.before_online = {k: v.detach().clone() for k, v in self.state_dict().items()}
                        self.optimizer_before_online = copy.deepcopy(
                            {k: v.state_dict() for k, v in self.optimizers.items()})
                        return super().begin_online()

                    def update(self, batch):
                        if self.phase == 'online':
                            self.online_batches.append({k: v.detach().clone() for k, v in batch.items()})
                        return super().update(batch)

                class RecordingReplay(replay_class):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.initial_size = len(self)
                        self.initial = {k: v[:self.size].copy() for k, v in self.data.items()}
                        self.calls = []
                        replays.append(self)

                    def sample(self, n, device='cpu', sampler='numpy'):
                        self.calls.append((n, sampler, len(self)))
                        return super().sample(n, device, sampler)

                base = ['--method', method, '--dataset', 'tiny-v0', '--output', directory,
                        '--offline-steps', '2', '--online-steps', '5', '--warmup-steps', '2',
                        '--eval-every', '5', '--eval-episodes', '1', '--device', 'cpu']
                offline_args = train.parser().parse_args(base + ['--run-name', 'offline', '--phase', 'offline',
                    '--corruption', 'observations', '--corruption-seed', '3', '--corruption-rate', '.5',
                    '--set', 'hidden_dim=8', '--set', 'batch_size=4',
                    '--set', 'hidden_layers=' + ('3' if method == 'uwmsg' else '1'),
                    '--set', 'num_critics=2'])
                online_args = train.parser().parse_args(base + ['--run-name', 'online', '--phase', 'online',
                    '--checkpoint', str(Path(directory) / 'offline' / 'offline.pt')])
                with patch.object(train.datasets, 'load', return_value=(raw, env, eval_env)), \
                     patch.object(train.datasets, 'reset', side_effect=lambda e, seed=None: e.reset(seed)), \
                     patch.object(train.datasets, 'step', side_effect=lambda e, a: e.step(a)), \
                     patch.object(train, method.upper(), RecordingLearner), \
                     patch.object(train, 'Replay', RecordingReplay), \
                     contextlib.redirect_stdout(io.StringIO()):
                    offline = train.run(offline_args)
                    saved = torch.load(offline / 'offline.pt', map_location='cpu', weights_only=False)
                    replays.clear()
                    online = train.run(online_args)

                agent = agents[-1]
                for key, value in saved['agent']['model'].items():
                    self.assertTrue(torch.equal(value, agent.before_online[key]), key)
                self.assertTrue(agent.online_batches)
                record = json.loads((online / 'config.json').read_text())
                source_record = json.loads((offline / 'config.json').read_text())
                self.assertEqual(record['offline_transitions_sha256'], source_record['offline_transitions_sha256'])
                self.assertEqual(record['normalization'], source_record['normalization'])
                summary = json.loads((online / 'summary.json').read_text())
                self.assertEqual(summary['status'], 'completed')
                self.assertEqual(summary['online_update_calls'], len(agent.online_batches))
                if method in ('iql', 'uwmsg'):
                    self.assertFalse(record['checkpoint_import']['weights_only'])
                    for name, optimizer in saved['agent']['optimizers'].items():
                        restored = agent.optimizer_before_online[name]
                        for param_id, state in optimizer['state'].items():
                            for key, value in state.items():
                                if torch.is_tensor(value):
                                    torch.testing.assert_close(value, restored['state'][param_id][key])
                                else:
                                    self.assertEqual(value, restored['state'][param_id][key])
                    self.assertEqual(len(replays), 1)
                    replay = replays[0]
                    self.assertEqual((replay.initial_size, len(replay), replay.capacity), (8, 13, 13))
                    np.testing.assert_array_equal(replay.data['rewards'][:8], replay.initial['rewards'])
                    self.assertTrue(np.all(replay.data['rewards'][8:] == 2))
                    self.assertTrue(all(sampler == 'numpy' for _, sampler, _ in replay.calls))
                    sample = replay.sample(20000)['rewards'].numpy()
                    self.assertAlmostEqual(float((sample == 1).mean()), 8 / 13, delta=.02)
                else:
                    self.assertTrue(record['checkpoint_import']['weights_only'])
                    self.assertEqual(len(replays), 2)
                    offline_replay, online_replay = replays
                    self.assertEqual(offline_replay.initial_size, 8)
                    self.assertEqual(online_replay.initial_size, 0)
                    self.assertEqual(len(online_replay), 5)
                    self.assertTrue(all(n == 2 and sampler == 'torch' for n, sampler, _ in offline_replay.calls))
                    self.assertTrue(all(n == 2 and sampler == 'without_replacement' for n, sampler, _ in online_replay.calls))
                    for batch in agent.online_batches:
                        self.assertEqual(batch['rewards'].reshape(-1).tolist(), [1., 1., 2., 2.])
                    for key, value in saved['agent']['model'].items():
                        if key.startswith('actor.'):
                            self.assertTrue(torch.equal(value, agent.offline_actor.state_dict()[key[6:]]), key)


if __name__ == '__main__':
    unittest.main()
