"""Corrupted offline pretraining, followed by clean online interaction."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

import datasets
from algorithms.iql import RIQL, RPEX, GaussianPolicy, EnsembleQ, Value, resolved_config
from algorithms.iql_standard import IQL, resolved_config as standard_iql_config
from algorithms.pex import PEX, resolved_config as pex_config
from algorithms.uwmsg import UWMSG, resolved_config as uwmsg_config
from baselines.tracer_stable.algorithms.tracer import TRACER, resolved_config as tracer_config
from corruption import Corruption, Normalizer
from replay import Replay, sample_mixture

ROOT = Path(__file__).resolve().parent
METHODS = ('riql_direct', 'riql_reduction', 'riql_warmup', 'riql_weighted', 'rpex', 'tracer_direct', 'tracer_retained', 'iql', 'pex', 'uwmsg')
TRACER_METHODS = ('tracer_direct', 'tracer_retained')
RETAINED_METHODS = ('tracer_retained', 'iql', 'uwmsg')
FORMAT = 'o2o-v1'


def source_hash():
    digest = hashlib.sha256()
    for path in sorted([*ROOT.glob('*.py'), *ROOT.glob('algorithms/*.py'),
                        *ROOT.glob('baselines/tracer_stable/algorithms/*.py'),
                        *ROOT.glob('baselines/tracer_stable/vendor/tracer_upstream/*.py')]):
        digest.update(str(path.relative_to(ROOT)).encode() + b'\0')
        digest.update(path.read_bytes())
    return digest.hexdigest()


def transition_hash(arrays):
    digest = hashlib.sha256()
    for key in ('observations', 'actions', 'rewards', 'next_observations', 'terminals'):
        value = np.ascontiguousarray(arrays[key])
        digest.update(key.encode() + b'\0' + value.dtype.str.encode() + b'\0')
        digest.update(json.dumps(list(value.shape), separators=(',', ':')).encode() + b'\0')
        digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


def native_transition_hash(arrays):
    """Five-field byte representation used by the previous D4RL native runs."""
    digest = hashlib.sha256()
    for key in ('observations', 'actions', 'rewards', 'next_observations', 'terminals'):
        value = arrays[key]
        if key in ('rewards', 'terminals'):
            value = value.reshape(-1)
        if key == 'terminals':
            value = value.astype(bool)
        value = np.ascontiguousarray(value)
        digest.update(key.encode() + b'\0' + value.dtype.str.encode() + b'\0')
        digest.update(json.dumps(list(value.shape), separators=(',', ':')).encode() + b'\0')
        digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


def runtime_versions():
    versions = {}
    for package in ('numpy', 'torch', 'h5py', 'gym', 'd4rl', 'mujoco-py', 'gymnasium', 'mujoco', 'minari', 'gymnasium-robotics'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--dataset', required=True)
    p.add_argument('--phase', choices=('both', 'offline', 'online'), default='both')
    p.add_argument('--checkpoint', help='Trusted offline .pt; begins a fresh online rollout, not an interrupted-run resume')
    p.add_argument('--allow-legacy-checkpoint', action='store_true', help='Explicitly allow an old RIQL/RPEX harness offline checkpoint')
    p.add_argument('--config', help='Optional learner settings JSON')
    p.add_argument('--set', action='append', default=[], metavar='KEY=JSON')
    p.add_argument('--offline-steps', type=int, default=1_000_000)
    p.add_argument('--online-steps', type=int, default=500_000, help='Total environment interactions, including warmup')
    p.add_argument('--warmup-steps', type=int, default=5000, help='Initial collection steps before online updates')
    p.add_argument('--offline-ratio-start', type=float, default=.5)
    p.add_argument('--offline-ratio-end', type=float, default=0.)
    p.add_argument('--reduction-steps', type=int, default=500_000)
    p.add_argument('--near-policy-temperature', type=float, default=1.)
    p.add_argument('--near-policy-floor', type=float, default=.05)
    p.add_argument('--corruption', choices=('none', 'observations', 'actions', 'rewards', 'dynamics'), default=None)
    p.add_argument('--corruption-rate', type=float, default=.3)
    p.add_argument('--epsilon', type=float, default=1.)
    p.add_argument('--corruption-seed', type=int, default=0, help='Shared dataset corruption seed, independent of learner seed')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--backend', choices=('legacy', 'gymnasium'), default='legacy')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--cache', default=str(ROOT / 'data'))
    p.add_argument('--output', default=str(ROOT / 'results'))
    p.add_argument('--run-name')
    p.add_argument('--eval-every', type=int, default=10_000)
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--dry-run', action='store_true', help='Validate and print configuration without loading datasets/environments')
    return p


def offline_ratio(step, start, end, reduction_steps):
    """The first online update uses start; update reduction_steps + 1 uses end."""
    return start + (end - start) * min(max(step - 1, 0) / reduction_steps, 1.)


def _native_checkpoint(state, args):
    """Import completed prior native HalfCheetah RIQL/RPEX offline packets."""
    schemas = {'D4RL_native_RPEX_completed_phase_v1': 'RPEX',
               'D4RL_native_RIQLDIRECT_completed_phase_v1': 'RIQLDIRECT'}
    name = schemas[state['schema']]
    if not args.allow_legacy_checkpoint:
        raise ValueError('Native checkpoint requires --allow-legacy-checkpoint')
    if args.dataset != 'halfcheetah-medium-replay-v2' or args.backend != 'legacy':
        raise ValueError('This native checkpoint requires halfcheetah-medium-replay-v2 and --backend legacy')
    sidecar = Path(args.checkpoint).with_name('config.json')
    if not sidecar.is_file():
        raise ValueError('Native checkpoint needs its original adjacent config.json')
    raw_config = sidecar.read_bytes()
    if hashlib.sha256(raw_config).hexdigest() != state.get('config_sha256'):
        raise ValueError('Native checkpoint config.json checksum mismatch')
    old = json.loads(raw_config)
    native = state.get('native_state', {})
    identity = state.get('data_identity', {})
    norm = state.get('normalization', {})
    if (state.get('phase') != 'offline' or native.get('phase') != 'offline'
            or native.get('schema') != f'external_native_{name}_full_boundary_packet_v1'
            or native.get('source_commit') != '35da71ee5151b6179d21b9a2b4ce1b6408aedd04'):
        raise ValueError('Unsupported or non-offline native checkpoint')
    if (native.get('data_identity') != identity or native.get('normalization') != norm
            or old.get('data_identity') != identity or old.get('normalization') != norm
            or old.get('phase') != 'offline' or old.get('run_id') != state.get('run_id')
            or old.get('source_sha256') != state.get('source_sha256')):
        raise ValueError('Native checkpoint and config identity differ')
    condition, seed = identity.get('condition'), identity.get('seed')
    if condition not in ('clean', 'observations', 'actions', 'rewards', 'dynamics') or type(seed) is not int:
        raise ValueError('Unsupported native corruption condition or seed')
    if seed != args.seed:
        raise ValueError('Native checkpoint seed differs; pass the checkpoint seed with --seed')
    if identity.get('online_corruption_rate') != 0.0:
        raise ValueError('Native checkpoint does not use the clean online protocol')
    profile = old['profile']
    if native.get('counters', {}).get('offline_updates') != profile.get('offline_updates'):
        raise ValueError('Native offline checkpoint did not complete its recorded budget')
    if old.get('actual_constructor_spaces', {}).get('observation', {}).get('shape') != [17] or old.get('actual_constructor_spaces', {}).get('action', {}).get('shape') != [6]:
        raise ValueError('Native checkpoint has unsupported environment dimensions')
    for field in ('HDF5_sha256', 'canonical_fivefield_sha256', 'provided_fivefield_sha256'):
        if not isinstance(identity.get(field), str) or len(identity[field]) != 64:
            raise ValueError('Native checkpoint is missing a data identity checksum')
    settings = {k: profile[k] for k in ('num_critics', 'sigma', 'quantile', 'hidden_dim',
                'hidden_layers', 'batch_size', 'learning_rate', 'expectile', 'beta',
                'discount', 'target_update_rate', 'deterministic_policy', 'normalize_states')}
    settings.update(offline_steps=profile['offline_updates'], normalization_epsilon=norm['epsilon'])
    for key in ('kappa', 'inv_temperature'):
        if key in profile:
            settings[key] = profile[key]
    native_model = native['nn_state']
    mapping = {'policy.': 'actor.', 'vf.': 'value.', 'critic.': 'critic.', 'target_critic.': 'target_critic.'}
    model = {}
    for key, value in native_model.items():
        prefix = next((prefix for prefix in mapping if key.startswith(prefix)), None)
        if prefix is None or not torch.is_tensor(value) or not torch.isfinite(value).all():
            raise ValueError(f'Unsupported or non-finite native model field: {key}')
        model[mapping[prefix] + key[len(prefix):]] = value
    corruption = dict(kind='clean' if condition == 'clean' else 'random',
                      target='observations' if condition == 'clean' else condition,
                      rate=profile['corruption_rate'], epsilon=profile['epsilon'], seed=seed)
    return dict(format=FORMAT, stage='offline', native_identity=identity,
                agent=dict(phase='offline', cfg=settings, model=model,
                           updates=native['counters']['offline_updates']),
                config=dict(backend='legacy', protocol=dict(dataset_id=args.dataset, backend='legacy',
                            dataset_files={'original': identity['HDF5_sha256']}),
                            offline_corruption=corruption),
                normalization=dict(enabled=True, mean=norm['mean'], scale=norm['std']))


def _load_checkpoint(args):
    if not args.checkpoint:
        return None
    # Checkpoints are executable pickle files. Only load a trusted user-supplied path.
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and state.get('schema') in ('D4RL_native_RPEX_completed_phase_v1', 'D4RL_native_RIQLDIRECT_completed_phase_v1'):
        return _native_checkpoint(state, args)
    if not isinstance(state, dict) or not isinstance(state.get('agent'), dict):
        raise ValueError('Checkpoint is not a supported offline harness checkpoint')
    legacy = state.get('format') != FORMAT
    if legacy and not args.allow_legacy_checkpoint:
        raise ValueError('Legacy checkpoint requires --allow-legacy-checkpoint')
    agent, config = state['agent'], state.get('config', {})
    if agent.get('phase') != 'offline' or state.get('stage', 'offline') != 'offline':
        raise ValueError('Only offline checkpoints can initialize a fresh online run')
    if not isinstance(agent.get('cfg'), dict) or not isinstance(agent.get('model'), dict):
        raise ValueError('Checkpoint needs saved learner cfg and model weights')
    if legacy and config.get('algorithm') not in ('riql_direct', 'riql_naive', 'rpex'):
        raise ValueError('Only legacy RIQL/RPEX offline models are compatible')
    if 'normalization' not in state or not config.get('protocol'):
        raise ValueError('Checkpoint needs normalization and dataset metadata')
    return state


def prepare(args, *, validate_source_online_replay=True):
    """Validate settings and restore an offline checkpoint.

    Alternate online runners validate their own replay protocol and can skip
    only the source runner's without-replacement minimum-buffer check.
    """
    if min(args.offline_steps, args.online_steps, args.warmup_steps) < 0:
        raise ValueError('Step budgets must be nonnegative')
    if min(args.eval_every, args.eval_episodes, args.threads, args.reduction_steps) <= 0:
        raise ValueError('Evaluation intervals, episodes, threads and reduction steps must be positive')
    for key in ('offline_ratio_start', 'offline_ratio_end', 'corruption_rate', 'near_policy_floor'):
        if not np.isfinite(getattr(args, key)) or not 0 <= getattr(args, key) <= 1:
            raise ValueError(f'{key} must be in [0, 1]')
    if not np.isfinite(args.epsilon) or args.epsilon < 0:
        raise ValueError('epsilon must be finite and nonnegative')
    if not np.isfinite(args.near_policy_temperature) or args.near_policy_temperature <= 0:
        raise ValueError('near_policy_temperature must be finite and positive')
    if args.phase != 'offline' and args.method in ('riql_direct', 'riql_warmup', 'rpex', 'pex', *TRACER_METHODS) and 0 < args.online_steps < args.warmup_steps:
        raise ValueError('online_steps must include all warmup_steps; lower --warmup-steps for a short run')
    if bool(args.checkpoint) != (args.phase == 'online'):
        raise ValueError('--phase online requires --checkpoint; checkpoints are only used with --phase online')
    if args.checkpoint and (args.config or args.set):
        raise ValueError('Checkpoint learner settings are restored from saved cfg; omit --config/--set')
    state = _load_checkpoint(args)
    def family(method):
        if method in TRACER_METHODS:
            return 'tracer'
        if method in ('iql', 'pex', 'uwmsg'):
            return method
        return 'riql_rpex'
    if state and family(state['agent']['cfg'].get('algorithm')) != family(args.method):
        raise ValueError('Checkpoints from different learner families are not interchangeable')
    cfg = dict(state['agent']['cfg']) if state else (json.loads(Path(args.config).read_text()) if args.config else {})
    for setting in args.set:
        key, value = setting.split('=', 1)
        if key in ('algorithm', 'env', 'task', 'dataset_id', 'seed', 'offline_steps', 'online_steps', 'corruption', 'corruption_target', 'near_policy_weighting'):
            raise ValueError(f'{key} is controlled by the CLI')
        cfg[key] = json.loads(value)
    corruption = dict(kind='clean' if args.corruption in (None, 'none') else 'random',
                      target=args.corruption if args.corruption not in (None, 'none') else 'observations',
                      rate=args.corruption_rate, epsilon=args.epsilon, seed=args.corruption_seed)
    if state:
        old = state['config']
        if state.get('format') == FORMAT:
            corruption = old['offline_corruption']
        else:
            corruption = dict(kind=old['corruption'], target=old['corruption_target'],
                              rate=old['offline_corruption_rate'], epsilon=old['epsilon'], seed=old['corruption_seed'])
        if args.corruption is not None and args.corruption != (corruption['target'] if corruption['kind'] == 'random' else 'none'):
            raise ValueError('Checkpoint corruption differs; reuse its saved offline data protocol')
    cfg.update(algorithm=args.method, env=args.dataset, task=args.dataset, seed=args.seed,
               offline_steps=state['agent']['cfg'].get('offline_steps', args.offline_steps) if state else args.offline_steps,
               online_steps=args.online_steps, corruption=corruption['kind'], corruption_target=corruption['target'],
               near_policy_weighting=args.method == 'riql_weighted',
               near_policy_temperature=args.near_policy_temperature, near_policy_floor=args.near_policy_floor)
    # The shared runner owns sampling and update timing, including checkpoint imports.
    source_replay = args.method in ('riql_direct', 'rpex', 'pex')
    tracer = args.method in TRACER_METHODS
    cfg.update(replay_sampling='without_replacement' if source_replay else 'with_replacement', offline_sampler='numpy' if tracer else 'torch',
               updates_before_transition=source_replay or tracer, updates_per_step=1,
               initial_collection_steps=args.warmup_steps if args.method in ('riql_direct', 'riql_warmup', 'rpex', 'pex', *TRACER_METHODS) else 0,
               online_offline_ratio='uniform_retained' if args.method in RETAINED_METHODS else .5 if args.method == 'pex' else 'linear_schedule' if args.method in ('riql_reduction', 'riql_weighted') else 0.)
    if args.method == 'uwmsg':
        cfg['offline_sampler'] = 'numpy'
    resolver = {'iql': standard_iql_config, 'pex': pex_config, 'uwmsg': uwmsg_config}.get(args.method, tracer_config if tracer else resolved_config)
    cfg = resolver(cfg)
    if type(cfg.get('batch_size', 256)) is not int or cfg.get('batch_size', 256) <= 0:
        raise ValueError('batch_size must be a positive integer')
    if args.method == 'pex' and (cfg['batch_size'] < 2 or cfg['batch_size'] % 2):
        raise ValueError('PEX requires an even batch size of at least two for equal offline/online sampling')
    minimum_online_batch = (cfg.get('batch_size', 256) + 1) // 2 if args.method == 'pex' else cfg.get('batch_size', 256)
    if (validate_source_online_replay and source_replay and args.phase != 'offline'
            and args.online_steps > args.warmup_steps + 1
            and args.warmup_steps + 1 < minimum_online_batch):
        raise ValueError('Source replay without replacement requires warmup_steps + 1 >= batch_size')
    return cfg, corruption, state


def _checkpoint_normalizer(state, raw, backend):
    old = state['config']
    protocol = old['protocol']
    if protocol.get('dataset_id') != raw.metadata.get('dataset_id'):
        raise ValueError('Checkpoint dataset_id differs')
    saved_backend = old.get('backend')
    if (saved_backend is not None and saved_backend != backend) or protocol.get('backend') != raw.metadata.get('backend'):
        raise ValueError('Checkpoint backend differs or is unknown; simulator backends cannot be reinterpreted')
    for key in ('env_id', 'env_spec', 'eval_env_spec', 'observation_encoding'):
        if key in protocol and protocol[key] != raw.metadata.get(key):
            raise ValueError(f'Checkpoint environment differs: {key}')
    if sorted(protocol.get('dataset_files', {}).values()) != sorted(raw.metadata.get('dataset_files', {}).values()):
        raise ValueError('Checkpoint dataset content differs')
    saved = state['normalization']
    norm = Normalizer(raw.arrays, False)
    norm.enabled = bool(saved['enabled'])
    norm.mean = np.asarray(saved['mean'], dtype=np.float32)
    norm.scale = np.asarray(saved['scale'], dtype=np.float32)
    shape = (raw.arrays['observations'].shape[1],)
    if norm.mean.shape != shape or norm.scale.shape != shape or not np.isfinite(norm.mean).all() or not np.isfinite(norm.scale).all() or (norm.scale <= 0).any():
        raise ValueError('Checkpoint normalization has invalid dimensions or values')
    return norm


def evaluate(agent, env, normalizer, episodes, seed, metadata):
    # Evaluation uses its own environment and does not consume training RNG.
    numpy_state, python_state, torch_state = np.random.get_state(), random.getstate(), torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps_state = torch.mps.get_rng_state() if agent.device.type == 'mps' else None
    returns, successes = [], []
    try:
        for episode in range(episodes):
            obs = datasets.reset(env, seed + episode)
            total, success = 0., False
            while True:
                action = agent.act(normalizer(obs), evaluate=True)
                if not np.isfinite(action).all():
                    raise FloatingPointError('Non-finite evaluation action')
                obs, reward, terminal, timeout, info = datasets.step(env, action)
                if not np.isfinite(reward):
                    raise FloatingPointError('Non-finite evaluation action/reward')
                total += reward
                success = success or bool(info.get('success', info.get('is_success', False)))
                if terminal or timeout:
                    break
            returns.append(total)
            successes.append(float(success))
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)
    lo, hi = metadata.get('ref_min_score'), metadata.get('ref_max_score')
    return dict(return_mean=float(np.mean(returns)), return_std=float(np.std(returns)),
                raw_returns_json=json.dumps(returns, allow_nan=False),
                normalized_return=None if lo is None or hi is None else float(100 * (np.mean(returns) - lo) / (hi - lo)),
                success_rate=float(np.mean(successes)))


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    return value


def run(args):
    cfg, corruption, state = prepare(args)
    if args.dry_run:
        print(json.dumps(dict(method=args.method, dataset=args.dataset, backend=args.backend,
                              phase=args.phase, settings=cfg, offline_corruption=corruption), indent=2))
        return None
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS unavailable')
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    name = args.run_name or f'{args.dataset.replace("/", "_")}_{args.method}_s{args.seed}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}'
    out = Path(args.output).resolve() / name
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='running', method=args.method, dataset=args.dataset, seed=args.seed,
                   phase=args.phase, env_steps=0, offline_update_calls=0, online_update_calls=0)
    started = time.perf_counter()
    train_env = eval_env = metrics_file = loss_file = None
    write_json(out / 'summary.json', summary)
    try:
        raw, train_env, eval_env = datasets.load(args.dataset, args.cache, args.backend)
        cfg.update(env=raw.metadata['dataset_id'], dataset_id=raw.metadata['dataset_id'])
        learner = {'iql': IQL, 'pex': PEX, 'uwmsg': UWMSG, 'rpex': RPEX}.get(args.method, TRACER if args.method in TRACER_METHODS else RIQL)
        agent = learner(raw.arrays['observations'].shape[1], raw.arrays['actions'].shape[1], cfg, device)
        cfg = agent.cfg
        if state:
            norm = _checkpoint_normalizer(state, raw, args.backend)
            if args.method in TRACER_METHODS:
                saved_agent = copy.deepcopy(state['agent'])
                # These are runner-owned online replay choices, not learned state.
                for key in ('algorithm', 'online_offline_ratio'):
                    saved_agent['cfg'][key] = cfg[key]
                agent.restore(saved_agent)
            elif args.method in ('iql', 'uwmsg'):
                agent.restore(state['agent'])
            else:
                agent.load_state_dict(state['agent']['model'], strict=True)
                agent.updates = int(state['agent'].get('updates', 0))
        needs_offline = args.phase != 'online' or args.method in ('riql_reduction', 'riql_weighted', 'pex', *RETAINED_METHODS)
        verify_native = bool(state and state.get('native_identity'))
        clean_hash = transition_hash(raw.arrays)
        if state and args.method in ('pex', *RETAINED_METHODS):
            if state['config'].get('clean_transitions_sha256') != clean_hash:
                raise ValueError('Checkpoint clean transitions differ or checksum is missing')
            if not state['config'].get('offline_transitions_sha256'):
                raise ValueError('Checkpoint offline transitions checksum is missing')
        offline = None
        poisoned_hash = None
        if needs_offline or verify_native:
            noise = Corruption(raw.arrays, corruption['kind'], corruption['target'], corruption['seed'], corruption['rate'], 0., corruption['epsilon'])
            poisoned = noise.offline(raw.arrays)
            poisoned_hash = transition_hash(poisoned)
            if state and state['config'].get('offline_transitions_sha256') not in (None, poisoned_hash):
                raise ValueError('Checkpoint reconstructed offline transitions differ')
            if verify_native:
                identity = state['native_identity']
                if (native_transition_hash(raw.arrays) != identity['canonical_fivefield_sha256']
                        or native_transition_hash(poisoned) != identity['provided_fivefield_sha256']
                        or noise.offline_changed != identity['corrupted_rows']):
                    raise ValueError('Native checkpoint reconstructed data differs')
            fitted = Normalizer(poisoned, cfg.get('normalize_states', True), cfg.get('normalization_epsilon', .001), 'both')
            if state:
                if norm.enabled != fitted.enabled or not np.array_equal(norm.mean, fitted.mean) or not np.array_equal(norm.scale, fitted.scale):
                    raise ValueError('Checkpoint normalization differs from reconstructed corrupted offline data')
            else:
                norm = fitted
            if needs_offline:
                capacity = len(raw) + (args.online_steps if args.method in RETAINED_METHODS and args.phase != 'offline' else 0)
                offline = Replay(capacity, agent.obs_dim, agent.action_dim, args.seed, arrays=norm.transform(poisoned))
        record = dict(method=args.method, dataset=args.dataset, backend=args.backend, seed=args.seed,
                      settings=copy.deepcopy(cfg), protocol=raw.metadata, offline_corruption=corruption,
                      phase_settings={}, arguments=vars(args), normalization=dict(enabled=norm.enabled, mean=norm.mean.tolist(), scale=norm.scale.tolist()),
                      checkpoint_import=None if state is None else dict(path=str(Path(args.checkpoint).resolve()), weights_only=args.method not in (*TRACER_METHODS, 'iql', 'uwmsg'),
                            sha256=datasets.sha256(args.checkpoint), native_identity=state.get('native_identity')),
                      source_sha256=source_hash(), packages=runtime_versions(), device=str(device),
                      clean_transitions_sha256=clean_hash,
                      offline_transitions_sha256=poisoned_hash if poisoned_hash is not None else (state['config'].get('offline_transitions_sha256') if state else None),
                      online_data='clean', replay_resume=False)
        write_json(out / 'config.json', record)
        metrics_file = (out / 'metrics.csv').open('w', newline='', buffering=1)
        writer = csv.DictWriter(metrics_file, fieldnames=('phase', 'step', 'env_steps', 'updates', 'elapsed_seconds', 'return_mean', 'return_std', 'raw_returns_json', 'normalized_return', 'success_rate'))
        writer.writeheader()
        loss_file = (out / 'train.jsonl').open('w', buffering=1)

        def log_loss(phase, step, values):
            if not all(np.isfinite(value) for value in values.values()):
                raise FloatingPointError(f'Non-finite {phase} loss')
            if step == 1 or step % 1000 == 0:
                loss_file.write(json.dumps(dict(phase=phase, step=step, env_steps=summary['env_steps'], **values), allow_nan=False) + '\n')

        def report(phase, step):
            score = evaluate(agent, eval_env, norm, args.eval_episodes, args.seed + 10_000, raw.metadata)
            writer.writerow(dict(phase=phase, step=step, env_steps=summary['env_steps'], updates=agent.updates, elapsed_seconds=time.perf_counter() - started, **score))
            summary[f'{phase}_final'] = score
            print(f'{args.method} {phase} {step}: return={score["return_mean"]:.3f}', flush=True)

        def save(stage):
            torch.save(_cpu(dict(format=FORMAT, stage=stage, agent=agent.checkpoint(), config=record,
                                 normalization=dict(enabled=norm.enabled, mean=norm.mean, scale=norm.scale))), out / f'{stage}.pt')

        if args.phase != 'online':
            phase_started = time.perf_counter()
            record['phase_settings']['offline'] = copy.deepcopy(agent.cfg)
            report('offline', 0)
            for step in range(1, args.offline_steps + 1):
                values = agent.update(offline.sample(cfg.get('batch_size', 256), device, sampler=cfg['offline_sampler']))
                summary['offline_update_calls'] += 1
                log_loss('offline', step, values)
                if step % args.eval_every == 0 or step == args.offline_steps:
                    report('offline', step)
            save('offline')
            summary['offline_seconds'] = time.perf_counter() - phase_started
        if args.phase != 'offline':
            phase_started = time.perf_counter()
            source_replay = args.method in ('riql_direct', 'rpex', 'pex')
            update_before = source_replay or args.method in TRACER_METHODS
            retained = args.method in RETAINED_METHODS
            online = offline if retained else Replay(1_000_000 if source_replay else max(args.online_steps, 1), agent.obs_dim, agent.action_dim,
                            args.seed if update_before else args.seed + 1)
            warmup = args.warmup_steps if args.method in ('riql_direct', 'riql_warmup', 'rpex', 'pex', *TRACER_METHODS) else 0
            if retained:
                record['online_replay'] = dict(sampling='uniform_with_replacement', layout='offline_and_online_single_buffer',
                                               initial_offline_size=len(online), capacity=online.capacity,
                                               expected_final_size=len(online) + args.online_steps)
            elif args.method == 'pex':
                record['online_replay'] = dict(layout='separate_offline_and_online', offline_fraction=.5,
                                               offline_sampling='torch_with_replacement', online_sampling='without_replacement')

            def begin_online():
                if source_replay:
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    if args.method == 'riql_direct':
                        # Source direct training uses a separately seeded process
                        # that constructs all networks before loading offline weights.
                        torch.manual_seed(args.seed)
                        dims = (cfg['hidden_dim'], cfg['hidden_layers'])
                        GaussianPolicy(agent.obs_dim, agent.action_dim, *dims)
                        EnsembleQ(agent.obs_dim, agent.action_dim, *dims, cfg['num_critics'])
                        Value(agent.obs_dim, *dims)
                agent.begin_online()
                record['phase_settings']['online'] = copy.deepcopy(agent.cfg)
                write_json(out / 'config.json', record)

            # WSRL-style RIQL collects with the pretrained policy. RPEX expands
            # policies from interaction zero, and only delays gradient updates.
            if warmup == 0 or update_before or args.online_steps == 0:
                begin_online()
            report('online', 0)
            obs = datasets.reset(train_env, args.seed)
            for step in range(1, args.online_steps + 1):
                action = agent.act(norm(obs), evaluate=False)
                if not np.isfinite(action).all():
                    raise FloatingPointError('Non-finite online action')
                if update_before and (step - 1 > warmup if retained else len(online) > warmup):
                    sampler = 'without_replacement' if source_replay else 'numpy'
                    size = cfg.get('batch_size', 256)
                    if args.method == 'pex':
                        first = offline.sample(size // 2, device, sampler='torch')
                        second = online.sample(size - size // 2, device, sampler='without_replacement')
                        batch = {key: torch.cat((first[key], second[key]), dim=0) for key in first}
                    else:
                        batch = online.sample(size, device, sampler=sampler)
                    values = agent.update(batch)
                    summary['online_update_calls'] += 1
                    log_loss('online', summary['online_update_calls'], values)
                next_obs, reward, terminal, timeout, _ = datasets.step(train_env, action)
                if not np.isfinite(reward) or not np.isfinite(next_obs).all():
                    raise FloatingPointError('Non-finite online transition')
                # Store clean simulator data. Time limits bootstrap; only terminals mask TD targets.
                online.add(dict(observations=norm(obs), actions=action, rewards=np.array([reward], np.float32),
                                next_observations=norm(next_obs), terminals=np.array([terminal], np.float32)))
                summary['env_steps'] = step
                obs = datasets.reset(train_env) if terminal or timeout else next_obs
                if args.method == 'riql_warmup' and warmup and step == warmup:
                    begin_online()
                if not update_before and step > warmup:
                    size = cfg.get('batch_size', 256)
                    if args.method in ('riql_reduction', 'riql_weighted'):
                        ratio = offline_ratio(step, args.offline_ratio_start, args.offline_ratio_end, args.reduction_steps)
                        batch = sample_mixture(offline, online, size, ratio, device)
                    else:
                        batch = online.sample(size, device)
                    values = agent.update(batch)
                    summary['online_update_calls'] += 1
                    if args.method in ('riql_reduction', 'riql_weighted'):
                        values['offline_ratio'] = ratio
                    log_loss('online', summary['online_update_calls'], values)
                if step % args.eval_every == 0 or step == args.online_steps:
                    report('online', step)
            save('online')
            summary['online_seconds'] = time.perf_counter() - phase_started
        write_json(out / 'config.json', record)
        summary['status'] = 'completed'
    except BaseException as error:
        summary.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        summary['elapsed_seconds'] = time.perf_counter() - started
        write_json(out / 'summary.json', summary)
        for resource in (metrics_file, loss_file, train_env, eval_env):
            if resource is not None:
                resource.close()
    return out


if __name__ == '__main__':
    options = parser().parse_args()
    try:
        run(options)
    except ValueError as error:
        raise SystemExit(str(error)) from error
