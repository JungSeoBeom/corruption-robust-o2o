"""Portable handoff from the previous native RPEX/RIQL offline packet."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import datasets
import train
from algorithms.iql import RIQL
from corruption import Normalizer


class Env:
    def __init__(self):
        self.step_count = 0
    def reset(self, seed=None):
        self.step_count = 0
        return np.zeros(17, np.float32)
    def step(self, action):
        self.step_count += 1
        return np.zeros(17, np.float32), 1., False, self.step_count == 2, {}
    def close(self):
        pass


class NativeCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(1)
        data = dict(observations=rng.normal(size=(8, 17)).astype('float32'),
                    next_observations=rng.normal(size=(8, 17)).astype('float32'),
                    actions=rng.normal(size=(8, 6)).astype('float32'),
                    rewards=rng.normal(size=(8, 1)).astype('float32'),
                    terminals=np.zeros((8, 1), 'float32'))
        self.raw = datasets.Dataset(data, np.zeros(8, bool),
                                    dict(dataset_id='halfcheetah-medium-replay-v2', backend='legacy',
                                         dataset_files={'new/path.hdf5': 'a' * 64}, env_id='test'))
        normalization = Normalizer(data, True, .001, 'both')
        norm = dict(mean=normalization.mean.tolist(), std=normalization.scale.tolist(),
                    fit='poisoned observations+next_observations', epsilon=.001)
        identity = dict(HDF5_sha256='a' * 64, canonical_fivefield_sha256=train.native_transition_hash(data),
                        provided_fivefield_sha256=train.native_transition_hash(data), corrupted_rows=0,
                        online_corruption_rate=0., seed=0, condition='clean')
        profile = dict(num_critics=2, sigma=3., quantile=.1, hidden_dim=8, hidden_layers=2,
                       batch_size=4, learning_rate=.0003, expectile=.7, beta=3., discount=.99,
                       target_update_rate=.005, deterministic_policy=False, normalize_states=True,
                       offline_updates=2, corruption_rate=0., epsilon=1., inv_temperature=3., kappa=.1)
        model = RIQL(17, 6, {**profile, 'offline_steps': 2})
        model.update({k: torch.from_numpy(v[:4]) for k, v in data.items()})
        self.reference = {k: v.clone() for k, v in model.state_dict().items()}
        prefixes = {'actor.': 'policy.', 'value.': 'vf.', 'target_critic.': 'target_critic.', 'critic.': 'critic.'}
        nn_state = {}
        for key, value in self.reference.items():
            prefix = next(k for k in prefixes if key.startswith(k))
            nn_state[prefixes[prefix] + key[len(prefix):]] = value
        conf = dict(phase='offline', run_id='test', source_sha256='source', profile=profile,
                    normalization=norm, data_identity=identity,
                    actual_constructor_spaces={'observation': {'shape': [17]}, 'action': {'shape': [6]}})
        conf_bytes = json.dumps(conf).encode()
        (self.root / 'config.json').write_bytes(conf_bytes)
        self.packet = dict(schema='D4RL_native_RPEX_completed_phase_v1', phase='offline', run_id='test',
                           source_sha256='source', data_identity=identity, normalization=norm,
                           config_sha256=hashlib.sha256(conf_bytes).hexdigest(),
                           native_state=dict(schema='external_native_RPEX_full_boundary_packet_v1',
                               source_commit='35da71ee5151b6179d21b9a2b4ce1b6408aedd04', phase='offline',
                               nn_state=nn_state, normalization=norm, data_identity=identity,
                               counters={'offline_updates': 2}))
        self.path = self.root / 'offline.pt'
        torch.save(self.packet, self.path)

    def args(self, method='rpex'):
        return train.parser().parse_args(['--method', method, '--dataset', 'halfcheetah-medium-replay-v2',
            '--backend', 'legacy', '--phase', 'online', '--checkpoint', str(self.path),
            '--allow-legacy-checkpoint', '--seed', '0', '--online-steps', '5', '--warmup-steps', '3',
            '--eval-every', '5', '--eval-episodes', '1', '--output', str(self.root), '--run-name', method])

    def test_native_rpex_can_initialize_fresh_online_run(self):
        cfg, _, state = train.prepare(self.args())
        model = RIQL(17, 6, cfg)
        model.load_state_dict(state['agent']['model'], strict=True)
        for key, value in self.reference.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        with patch.object(train.datasets, 'load', return_value=(self.raw, Env(), Env())), contextlib.redirect_stdout(io.StringIO()):
            out = train.run(self.args())
        summary = json.loads((out / 'summary.json').read_text())
        self.assertEqual((summary['status'], summary['env_steps'], summary['online_update_calls']), ('completed', 5, 1))
        self.assertTrue((out / 'online.pt').exists())

    def test_rejects_mismatched_seed_source_or_incomplete_training(self):
        args = self.args()
        args.seed = 1
        with self.assertRaisesRegex(ValueError, 'seed differs'):
            train.prepare(args)
        args.seed = 0
        self.packet['native_state']['counters']['offline_updates'] = 1
        torch.save(self.packet, self.path)
        with self.assertRaisesRegex(ValueError, 'did not complete'):
            train.prepare(args)
        self.packet['native_state']['counters']['offline_updates'] = 2
        self.packet['native_state']['source_commit'] = 'different'
        torch.save(self.packet, self.path)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            train.prepare(args)

    def test_rejects_changed_data_and_config(self):
        self.raw.arrays['rewards'][0, 0] += 1
        with patch.object(train.datasets, 'load', return_value=(self.raw, Env(), Env())), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'reconstructed data differs'):
                train.run(self.args())
        (self.root / 'config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            train.prepare(self.args())


if __name__ == '__main__':
    unittest.main()
