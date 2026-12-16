"""Fine-tune a completed RIQL or IQL checkpoint with SAC or TD3 and a replay policy."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

import datasets
from algorithms.riql_sac import RIQLSAC
from algorithms.riql_td3 import RIQLTD3
from algorithms.online_finetuning import add_online_arguments, online_configuration
from algorithms.replay_schemes import LinearReplaySampler, ActorLikelihoodReplay
from algorithms.balanced_replay import BalancedReplay
from corruption import Corruption, Normalizer
from replay import Replay
from train import (_checkpoint_normalizer, _cpu, evaluate,
                   parser as train_parser, prepare, runtime_versions, source_hash,
                   transition_hash, write_json)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    add_online_arguments(p)
    p.add_argument('--checkpoint', required=True, help='Trusted completed offline checkpoint')
    p.add_argument('--offline-algorithm', choices=('riql', 'iql'), default='riql')
    p.add_argument('--dataset', required=True, choices=('halfcheetah-medium-v2', 'halfcheetah-medium-replay-v2', 'hopper-medium-v2', 'hopper-medium-replay-v2', 'walker2d-medium-v2', 'walker2d-medium-replay-v2'))
    p.add_argument('--mode', required=True, choices=('retained', 'wsrl', 'oracle_mask', 'linear', 'arb', 'balanced'))
    p.add_argument('--oracle-filter', action='store_true', help='Remove selected corrupted offline rows before ARB or balanced replay')
    p.add_argument('--condition', required=True, choices=('clean', 'observations', 'actions', 'rewards', 'dynamics'))
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--online-steps', type=int, default=500_000)
    p.add_argument('--warmup-steps', type=int, default=5_000)
    p.add_argument('--cache', default='data')
    p.add_argument('--output', required=True)
    p.add_argument('--run-name', required=True)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--eval-every', type=int, default=10_000)
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--arb-temperature', type=float, default=5.)
    p.add_argument('--arb-refresh', type=int, default=1000)
    return p


def selected_corruption(n, corruption):
    """Reproduce the corruption selection draw, before any noise is generated."""
    if corruption['kind'] == 'clean':
        return np.zeros(n, dtype=bool)
    if corruption['kind'] != 'random':
        raise ValueError('Only the original clean/random corruption is supported')
    return np.random.RandomState(corruption['seed']).random_sample(n) < corruption['rate']


def reconstruct(raw, state, corruption):
    """Verify the original and poisoned transitions and saved normalization."""
    norm = _checkpoint_normalizer(state, raw, 'legacy')
    noise = Corruption(raw.arrays, corruption['kind'], corruption['target'], corruption['seed'],
                       corruption['rate'], 0., corruption['epsilon'])
    poisoned = noise.offline(raw.arrays)
    config = state['config']
    if (transition_hash(raw.arrays) != config.get('clean_transitions_sha256')
            or transition_hash(poisoned) != config.get('offline_transitions_sha256')):
        raise ValueError('Offline checkpoint transition checksum mismatch')
    cfg = state['agent']['cfg']
    fitted = Normalizer(poisoned, cfg.get('normalize_states', True),
                        cfg.get('normalization_epsilon', .001), 'both')
    if (norm.enabled != fitted.enabled or not np.array_equal(norm.mean, fitted.mean)
            or not np.array_equal(norm.scale, fitted.scale)):
        raise ValueError('Offline checkpoint normalization differs from reconstructed data')
    selected = selected_corruption(len(raw), corruption)
    # A selected row can remain byte-identical when a feature has zero variance.
    field = {'observations': 'observations', 'actions': 'actions', 'rewards': 'rewards',
             'dynamics': 'next_observations'}[corruption['target']]
    changed = (poisoned[field] != raw.arrays[field]).reshape(len(raw), -1).any(axis=1)
    if np.any(changed & ~selected):
        raise ValueError('Reconstructed corruption mask does not match modified data')
    return norm, poisoned, selected


def run(args):
    online_algorithm, online_cfg = online_configuration(args)
    if args.oracle_filter and args.mode not in ('arb', 'balanced'):
        raise ValueError('--oracle-filter requires --mode arb or balanced')
    if args.online_steps < 0 or args.warmup_steps < 0 or args.warmup_steps > args.online_steps:
        raise ValueError('Invalid online or warmup budget')
    if min(args.eval_every, args.eval_episodes, args.threads) < 1:
        raise ValueError('Evaluation settings and threads must be positive')
    offline_algorithm = getattr(args, 'offline_algorithm', 'riql')
    offline_method = 'iql' if offline_algorithm == 'iql' else 'riql_direct'
    method = f'{offline_algorithm}_{online_algorithm}'
    checkpoint_path = Path(args.checkpoint)
    packet = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    old_args = train_parser().parse_args([
        '--method', offline_method, '--dataset', args.dataset, '--backend', 'legacy',
        '--phase', 'online', '--checkpoint', args.checkpoint, '--seed', str(args.seed),
        '--online-steps', str(args.online_steps), '--warmup-steps', str(args.warmup_steps)])
    # Restore the offline source; this runner samples online with replacement.
    cfg, corruption, state = prepare(old_args, validate_source_online_replay=False)
    saved = state['config']
    expected_condition = corruption['target'] if corruption['kind'] == 'random' else 'clean'
    if (expected_condition != args.condition or corruption['seed'] != args.seed
            or state['agent']['cfg'].get('seed') != args.seed
            or saved.get('seed') != args.seed or saved.get('method') != offline_method
            or saved.get('dataset') != args.dataset
            or saved.get('online_data') != 'clean'):
        raise ValueError('Offline checkpoint dataset, seed, condition or clean-online protocol differs')
    if (state['agent'].get('updates') != state['agent']['cfg'].get('offline_steps')
            or not state['agent'].get('updates')):
        raise ValueError('Offline checkpoint has not completed its offline budget')
    sidecar = checkpoint_path.with_name('config.json')
    if not sidecar.is_file():
        raise ValueError('Offline checkpoint needs its adjacent config.json')
    original_config = json.loads(sidecar.read_bytes())
    for key in ('method', 'dataset', 'backend', 'seed', 'settings', 'protocol',
                'offline_corruption', 'normalization', 'clean_transitions_sha256',
                'offline_transitions_sha256', 'source_sha256'):
        if original_config.get(key) != saved.get(key):
            raise ValueError(f'Offline checkpoint config differs from sidecar: {key}')
    config_sha256 = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    cfg.update(algorithm=method, replay_sampling='with_replacement',
               updates_before_transition=False, updates_per_step=1,
               initial_collection_steps=args.warmup_steps,
               online_offline_ratio=('online_only' if args.mode == 'wsrl' else
                                     'linear_schedule' if args.mode == 'linear' else
                                     'learned_priority' if args.mode == 'balanced' else
                                     'actor_likelihood_priority' if args.mode == 'arb' else 'uniform_retained'))
    cfg.update(online_cfg)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    out = Path(args.output).resolve() / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='running', method=method, online_algorithm=online_algorithm,
                   mode=args.mode, oracle_filter=args.oracle_filter, seed=args.seed,
                   env_steps=0, online_update_calls=0)
    if online_algorithm == 'td3':
        summary['online_actor_update_calls'] = 0
    write_json(out / 'summary.json', summary)
    started = time.perf_counter()
    train_env = eval_env = metrics_file = loss_file = None
    try:
        raw, train_env, eval_env = datasets.load(args.dataset, args.cache, 'legacy')
        norm, poisoned, selected = reconstruct(raw, state, corruption)
        obs_dim, action_dim = raw.arrays['observations'].shape[1], raw.arrays['actions'].shape[1]
        learner = RIQLTD3 if online_algorithm == 'td3' else RIQLSAC
        agent = learner(obs_dim, action_dim, cfg, device)
        if offline_algorithm == 'iql':
            agent.load_iql(state['agent']['model'])
        else:
            agent.load_riql(state['agent']['model'])
        agent.begin_online()
        initial = None
        if args.mode != 'wsrl':
            keep = ~selected if args.mode == 'oracle_mask' or args.oracle_filter else np.ones(len(raw), dtype=bool)
            initial = norm.transform({key: value[keep] for key, value in poisoned.items()})
        initial_size = 0 if initial is None else len(initial['rewards'])
        separate = args.mode in ('linear', 'balanced')
        offline = Replay(initial_size, obs_dim, action_dim, args.seed, arrays=initial) if separate else None
        replay = Replay(max(args.online_steps + (0 if separate else initial_size), 1), obs_dim, action_dim, args.seed, arrays=None if separate else initial)
        sampler = None
        if args.mode == 'linear':
            sampler = LinearReplaySampler(offline, replay, args.online_steps, rho0=.5)
        elif args.mode == 'arb':
            sampler = ActorLikelihoodReplay(replay, initial_size, seed=args.seed,
                                            temperature=args.arb_temperature, refresh_interval=args.arb_refresh)
        record = dict(method=method, online_algorithm=online_algorithm,
                      mode=args.mode, seed=args.seed, dataset=raw.metadata['dataset_id'],
                      backend='legacy', settings=copy.deepcopy(agent.cfg), arguments=vars(args),
                      protocol=raw.metadata, offline_corruption=corruption,
                      normalization=dict(enabled=norm.enabled, mean=norm.mean.tolist(), scale=norm.scale.tolist()),
                      checkpoint_import=dict(path=str(Path(args.checkpoint).resolve()), sha256=datasets.sha256(args.checkpoint),
                                             checkpoint_format=packet['format'], config_sha256=config_sha256,
                                             note=f'{offline_algorithm.upper()} actor and twin critics initialize {online_algorithm.upper()}; optimizers are fresh'),
                      clean_transitions_sha256=transition_hash(raw.arrays),
                      offline_transitions_sha256=transition_hash(poisoned),
                      corruption_selection_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
                      selected_corrupt_rows=int(selected.sum()), initial_offline_replay_size=initial_size,
                      oracle_filter=args.oracle_filter,
                      initial_offline_replay_sha256=transition_hash(initial) if initial is not None else None,
                      replay_capacity=replay.capacity,
                      replay_sampling=('separate_buffers_linear_mix' if args.mode == 'linear' else
                                       'balanced_ratio_prioritized' if args.mode == 'balanced' else
                                       'actor_likelihood_prioritized' if args.mode == 'arb' else
                                       'single_buffer_uniform_with_replacement'),
                      replay_settings=({'rho0': .5, 'decay_steps': args.online_steps} if args.mode == 'linear' else
                                       {'temperature': args.arb_temperature, 'log_prob_clip': [-30., 10.],
                                        'refresh_interval': args.arb_refresh, 'new_transition_weight': 1.,
                                        'action_atanh_epsilon': 1e-6, 'offline_and_online_weighted': True,
                                        'interpretation': 'ARB-inspired transition-level SAC log density'} if args.mode == 'arb' else
                                       {'ratio_network': 'two_hidden_layers_256_relu', 'ratio_learning_rate': 3e-4,
                                        'priority_exponent': .2, 'initial_online_fraction': .75,
                                        'initial_online_fraction_warmup_adjusted': True,
                                        'interpretation': 'PQE-inspired balanced replay without pessimistic Q ensemble'} if args.mode == 'balanced' else {}),
                      online_data='clean', warmup_policy=f'{online_algorithm}_policy_initialized_from_{offline_algorithm}',
                      update_timing='after_transition_when_step_exceeds_warmup', updates_per_step=1,
                      source_sha256=source_hash(), packages=runtime_versions(), device=str(device))
        write_json(out / 'config.json', record)
        metrics_file = (out / 'metrics.csv').open('w', newline='', buffering=1)
        fields = ('phase', 'step', 'env_steps', 'updates', 'elapsed_seconds', 'return_mean',
                  'return_std', 'raw_returns_json', 'normalized_return', 'success_rate')
        writer = csv.DictWriter(metrics_file, fieldnames=fields)
        writer.writeheader()
        loss_file = (out / 'train.jsonl').open('w', buffering=1)

        def report(step):
            score = evaluate(agent, eval_env, norm, args.eval_episodes, args.seed + 10_000, raw.metadata)
            writer.writerow(dict(phase='online', step=step, env_steps=summary['env_steps'],
                                 updates=agent.updates, elapsed_seconds=time.perf_counter()-started, **score))
            summary['online_final'] = score
            write_json(out / 'summary.json', summary)
            print(f'{method} {args.mode} online {step}: return={score["return_mean"]:.3f}', flush=True)

        report(0)
        obs = datasets.reset(train_env, args.seed)
        for step in range(1, args.online_steps + 1):
            action = agent.act(norm(obs), evaluate=False)
            if not np.isfinite(action).all():
                raise FloatingPointError('Non-finite action')
            next_obs, reward, terminal, timeout, _ = datasets.step(train_env, action)
            if not np.isfinite(reward) or not np.isfinite(next_obs).all():
                raise FloatingPointError('Non-finite transition')
            transition = dict(observations=norm(obs), actions=action, rewards=np.array([reward], np.float32),
                              next_observations=norm(next_obs), terminals=np.array([terminal], np.float32))
            if args.mode == 'arb':
                sampler.add(transition)
            elif args.mode == 'balanced' and sampler is not None:
                sampler.add(transition)
            else:
                replay.add(transition)
            summary['env_steps'] = step
            obs = datasets.reset(train_env) if terminal or timeout else next_obs
            if step == args.warmup_steps:
                start = 0 if separate else initial_size
                warmup = {key: value[start:start + step] for key, value in replay.data.items()}
                summary['warmup_transitions_sha256'] = transition_hash(warmup)
                summary['warmup_transitions'] = step
                write_json(out / 'summary.json', summary)
            if args.mode == 'balanced' and sampler is None and step >= args.warmup_steps:
                sampler = BalancedReplay(offline, replay, device, seed=args.seed, initial_online_fraction=.75,
                                         warmup_steps=max(args.warmup_steps, 1))
            if step > args.warmup_steps:
                if args.mode == 'linear':
                    batch = sampler.sample(agent.cfg['batch_size'], step, device)
                    values = agent.update(batch)
                    values.update(offline_ratio_requested=sampler.ratio(step),
                                  sampled_offline_fraction=float(batch['_offline'].mean().item()))
                elif args.mode == 'arb':
                    sampler.maybe_refresh(agent, step)
                    batch = sampler.sample(agent.cfg['batch_size'], device)
                    values = agent.update(batch)
                    values.update(sampler.diagnostics())
                elif args.mode == 'balanced':
                    batch = sampler.sample(agent.cfg['batch_size'])
                    values = agent.update(batch)
                    values.update(sampler.update(batch))
                else:
                    values = agent.update(replay.sample(agent.cfg['batch_size'], device))
                summary['online_update_calls'] += 1
                if online_algorithm == 'td3':
                    summary['online_actor_update_calls'] += int(values['actor_updated'])
                if not all(np.isfinite(value) for value in values.values()):
                    raise FloatingPointError(f'Non-finite {online_algorithm.upper()} loss')
                if summary['online_update_calls'] == 1 or summary['online_update_calls'] % 1000 == 0:
                    loss_file.write(json.dumps(dict(step=step, **values), allow_nan=False) + '\n')
            if step % args.eval_every == 0 or step == args.online_steps:
                report(step)
        torch.save(_cpu(dict(format=f'{offline_algorithm}-{online_algorithm}-v1', stage='online', agent=agent.checkpoint(), config=record,
                             normalization=dict(enabled=norm.enabled, mean=norm.mean, scale=norm.scale))), out / 'online.pt')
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
    try:
        run(parser().parse_args())
    except ValueError as error:
        raise SystemExit(str(error)) from error
