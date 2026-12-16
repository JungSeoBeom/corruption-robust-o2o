"""Small real-learner runs against a synthetic environment; no dataset downloads."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


class TinyEnv:
    def __init__(self):
        self.actions = []
        self.tick = 0
        self.closed = False

    def reset(self, seed=None):
        self.tick = 0
        return np.array([0., 1.], np.float32)

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        self.tick += 1
        return np.array([self.tick, 1.], np.float32), 2., False, self.tick == 2, {}

    def close(self):
        self.closed = True


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = TinyEnv()
        self.eval_env = TinyEnv()
        states = np.arange(16, dtype=np.float32).reshape(8, 2)
        arrays = dict(observations=states, next_observations=states + 1,
                      actions=np.zeros((8, 1), np.float32), rewards=np.ones((8, 1), np.float32),
                      terminals=np.zeros((8, 1), np.float32))
        self.raw = train.datasets.Dataset(arrays, np.zeros(8, bool),
                                         dict(dataset_id='tiny-v0', backend='legacy', env_id='Tiny-v0'))
        self.created = []
        outer = self

        class Record:
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.events, self.batches = [], []
                outer.created.append(self)

            def act(self, obs, evaluate=False):
                if not evaluate:
                    self.events.append(('act', self.phase, len(outer.env.actions)))
                return super().act(obs, evaluate)

            def begin_online(self):
                self.events.append(('begin', self.phase, len(outer.env.actions)))
                return super().begin_online()

            def update(self, batch):
                self.batches.append((self.phase, {k: v.clone() for k, v in batch.items()}))
                return super().update(batch)

        class RecordRIQL(Record, train.RIQL):
            pass

        class RecordRPEX(Record, train.RPEX):
            pass

        self.patches = [patch.object(train.datasets, 'load', return_value=(self.raw, self.env, self.eval_env)),
                        patch.object(train.datasets, 'reset', side_effect=lambda env, seed=None: env.reset(seed)),
                        patch.object(train.datasets, 'step', side_effect=lambda env, action: env.step(action)),
                        patch.object(train, 'RIQL', RecordRIQL), patch.object(train, 'RPEX', RecordRPEX)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def args(self, method='riql_reduction', name='run', **overrides):
        values = ['--method', method, '--dataset', 'tiny-v0', '--output', str(self.root), '--run-name', name,
                  '--offline-steps', '2', '--online-steps', '5', '--warmup-steps', '3',
                  '--eval-every', '3', '--eval-episodes', '1', '--device', 'cpu',
                  '--set', 'hidden_dim=8', '--set', 'hidden_layers=1', '--set', 'num_critics=2', '--set', 'batch_size=4']
        args = train.parser().parse_args(values)
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def run_quiet(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            return train.run(args)

    def test_warmup_is_pretrained_collection_without_updates(self):
        with patch.object(train.Corruption, 'online', side_effect=AssertionError('online corruption is forbidden')):
            out = self.run_quiet(self.args('riql_warmup'))
        agent = self.created[-1]
        self.assertEqual([event[1] for event in agent.events if event[0] == 'act'], ['offline'] * 3 + ['online'] * 2)
        self.assertEqual([event[2] for event in agent.events if event[0] == 'begin'], [3])
        batches = [batch for phase, batch in agent.batches if phase == 'online']
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertNotIn('_offline', batch)
            self.assertTrue(torch.all(batch['rewards'] == 2))
            self.assertTrue(torch.all(batch['terminals'] == 0))  # Timeouts bootstrap.
        summary = json.loads((out / 'summary.json').read_text())
        self.assertEqual((summary['env_steps'], summary['online_update_calls']), (5, 2))
        self.assertTrue(self.env.closed and self.eval_env.closed)

    def test_rpex_expands_from_start_but_delays_updates(self):
        self.run_quiet(self.args('rpex'))
        agent = self.created[-1]
        self.assertEqual([event[2] for event in agent.events if event[0] == 'begin'], [0])
        self.assertIsNotNone(agent.offline_actor)
        self.assertEqual([phase for phase, _ in agent.batches], ['offline'] * 2 + ['online'])
        self.assertTrue(all(event[1] == 'online' for event in agent.events if event[0] == 'act'))

    def test_source_online_first_update_before_transition_after_warmup(self):
        for method in ('riql_direct', 'rpex'):
            with self.subTest(method=method):
                self.env.actions.clear()
                out = self.run_quiet(self.args(method, name=method, online_steps=8, warmup_steps=3))
                agent = self.created[-1]
                online = [batch for phase, batch in agent.batches if phase == 'online']
                self.assertEqual(len(online), 4)
                summary = json.loads((out / 'summary.json').read_text())
                self.assertEqual(summary['online_update_calls'], 4)
                record = json.loads((out / 'config.json').read_text())
                self.assertTrue(record['settings']['updates_before_transition'])
                self.assertEqual(record['settings']['replay_sampling'], 'without_replacement')

    def test_checkpoint_allows_path_relocation_but_rejects_changed_content(self):
        self.raw.metadata['dataset_files'] = {'/old/machine/data.hdf5': 'same-content-sha'}
        out = self.run_quiet(self.args(phase='offline'))
        args = self.args(name='moved', phase='online', checkpoint=str(out / 'offline.pt'), set=[])
        self.raw.metadata['dataset_files'] = {'/new/machine/data.hdf5': 'same-content-sha'}
        self.run_quiet(args)
        self.raw.metadata['dataset_files'] = {'/new/machine/data.hdf5': 'different-content-sha'}
        args.run_name = 'changed'
        with self.assertRaisesRegex(ValueError, 'content'):
            self.run_quiet(args)

    def test_warmup_requires_enough_interactions(self):
        for method in ('riql_direct', 'riql_warmup', 'rpex'):
            with self.assertRaisesRegex(ValueError, 'warmup_steps'):
                train.prepare(self.args(method, online_steps=2, warmup_steps=3))

    def test_loss_diagnostics_are_saved(self):
        out = self.run_quiet(self.args('riql_weighted'))
        rows = [json.loads(line) for line in (out / 'train.jsonl').read_text().splitlines()]
        self.assertEqual([row['phase'] for row in rows], ['offline', 'online'])
        self.assertIn('offline_ratio', rows[1])
        self.assertIn('weight_min', rows[1])
        self.assertTrue(all(np.isfinite(row['critic_loss']) for row in rows))

    def test_reduction_schedule_and_weighted_masks(self):
        mixtures = []
        original = train.sample_mixture

        def sample(*args):
            batch = original(*args)
            mixtures.append((args[3], batch['_offline'].clone()))
            return batch

        with patch.object(train, 'sample_mixture', side_effect=sample):
            self.run_quiet(self.args('riql_weighted', online_steps=3, reduction_steps=2))
        self.assertEqual([ratio for ratio, _ in mixtures], [.5, .25, 0.])
        self.assertEqual([mask.sum().item() for _, mask in mixtures], [2, 1, 0])
        self.assertTrue(self.created[-1].cfg['near_policy_weighting'])

    def test_checkpoint_import_uses_saved_architecture_and_normalization(self):
        out = self.run_quiet(self.args('riql_reduction', phase='offline', corruption='observations'))
        state = torch.load(out / 'offline.pt', map_location='cpu', weights_only=False)
        self.assertEqual(state['agent']['cfg']['hidden_dim'], 8)
        self.assertTrue(all(value.device.type == 'cpu' for value in state['agent']['model'].values()))
        args = self.args('riql_warmup', name='online', phase='online', checkpoint=str(out / 'offline.pt'), set=[])
        second = self.run_quiet(args)
        self.assertEqual(self.created[-1].cfg['hidden_dim'], 8)
        record = json.loads((second / 'config.json').read_text())
        self.assertEqual(record['normalization'], json.loads((out / 'config.json').read_text())['normalization'])
        self.assertEqual(record['checkpoint_import']['weights_only'], True)
        self.assertFalse(record['replay_resume'])
        self.assertFalse((second / 'offline.pt').exists())

    def test_tracer_offline_checkpoint_and_online_direct(self):
        offline = self.run_quiet(self.args('tracer_direct', phase='offline'))
        args = self.args('tracer_direct', name='tracer-online', phase='online',
                         checkpoint=str(offline / 'offline.pt'), set=[])
        online = self.run_quiet(args)
        summary = json.loads((online / 'summary.json').read_text())
        record = json.loads((online / 'config.json').read_text())
        self.assertEqual(summary['online_update_calls'], 1)
        self.assertTrue(record['settings']['updates_before_transition'])
        self.assertEqual(record['settings']['offline_sampler'], 'numpy')
        state = torch.load(online / 'online.pt', map_location='cpu', weights_only=False)
        self.assertEqual(state['agent']['updates'], 3)
        self.assertEqual(state['agent']['tracer_state']['phase_updates'], 1)

    def test_tracer_retained_reconstructs_checkpoint_and_samples_single_buffer(self):
        offline_run = self.run_quiet(self.args('tracer_direct', phase='offline', corruption='observations'))
        source = offline_run / 'offline.pt'
        replay_instances = []
        original = train.Replay

        class RecordingReplay(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.initial = {key: value[:self.size].copy() for key, value in self.data.items()}
                replay_instances.append(self)

        args = self.args('tracer_retained', name='retained', phase='online', checkpoint=str(source), set=[])
        with patch.object(train, 'Replay', RecordingReplay):
            run = self.run_quiet(args)
        self.assertEqual(len(replay_instances), 1)
        replay = replay_instances[0]
        self.assertEqual((replay.size, replay.capacity), (13, 13))
        for key in replay.initial:
            np.testing.assert_array_equal(replay.data[key][:8], replay.initial[key])
        self.assertTrue(np.all(replay.data['rewards'][8:13] == 2.))
        rewards = replay.sample(20000)['rewards'].numpy()
        self.assertAlmostEqual(float((rewards == 1.).mean()), 8 / 13, delta=.02)
        record = json.loads((run / 'config.json').read_text())
        source_record = json.loads((offline_run / 'config.json').read_text())
        for key in ('clean_transitions_sha256', 'offline_transitions_sha256', 'normalization'):
            self.assertEqual(record[key], source_record[key])
        self.assertEqual(record['online_replay']['initial_offline_size'], 8)
        self.assertEqual(record['online_replay']['capacity'], 13)
        summary = json.loads((run / 'summary.json').read_text())
        self.assertEqual(summary['online_update_calls'], 1)
        self.raw.arrays['observations'][0, 0] += 10
        args.run_name = 'changed-retained'
        with self.assertRaisesRegex(ValueError, 'clean transitions differ'):
            self.run_quiet(args)

    def test_checkpoint_rejects_other_dataset_and_backend(self):
        out = self.run_quiet(self.args(phase='offline'))
        source = out / 'offline.pt'
        args = self.args(name='bad', phase='online', checkpoint=str(source), set=[])
        self.raw.metadata['dataset_id'] = 'different-v0'
        with self.assertRaisesRegex(ValueError, 'dataset_id'):
            self.run_quiet(args)
        self.raw.metadata['dataset_id'] = 'tiny-v0'
        with self.assertRaisesRegex(ValueError, 'backend'):
            self.run_quiet(self.args(name='bad-backend', phase='online', checkpoint=str(source), set=[], backend='gymnasium'))

    def test_legacy_import_requires_explicit_opt_in_and_offline_phase(self):
        out = self.run_quiet(self.args(phase='offline'))
        state = torch.load(out / 'offline.pt', map_location='cpu', weights_only=False)
        state.pop('format')
        state['config'].update(algorithm='riql_direct', corruption='clean', corruption_target='observations',
                               offline_corruption_rate=.3, epsilon=1., corruption_seed=0)
        legacy = self.root / 'legacy.pt'
        torch.save(state, legacy)
        args = self.args(phase='online', checkpoint=str(legacy), set=[])
        with self.assertRaisesRegex(ValueError, 'allow-legacy'):
            train.prepare(args)
        args.allow_legacy_checkpoint = True
        cfg, _, _ = train.prepare(args)
        self.assertEqual(cfg['hidden_dim'], 8)
        state['agent']['phase'] = 'online'
        torch.save(state, legacy)
        with self.assertRaisesRegex(ValueError, 'Only offline'):
            train.prepare(args)

    def test_dry_run_does_not_load_data_or_create_outputs(self):
        args = self.args(dry_run=True)
        with patch.object(train.datasets, 'load', side_effect=AssertionError('must not load')):
            self.assertIsNone(self.run_quiet(args))
        self.assertFalse((self.root / 'run').exists())
        args.offline_ratio_start = float('nan')
        with self.assertRaisesRegex(ValueError, 'offline_ratio_start'):
            train.prepare(args)

    def test_zero_budgets_still_evaluate_and_refuse_overwrite(self):
        out = self.run_quiet(self.args(offline_steps=0, online_steps=0))
        summary = json.loads((out / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'completed')
        self.assertEqual(summary['online_update_calls'], 0)
        self.assertTrue((out / 'offline.pt').exists() and (out / 'online.pt').exists())
        with self.assertRaises(FileExistsError):
            self.run_quiet(self.args(offline_steps=0, online_steps=0))


if __name__ == '__main__':
    unittest.main()
