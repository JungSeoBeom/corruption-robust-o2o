"""Official datasets and their environments. Dataset and simulator versions are separate."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import urllib.request
import numpy as np

ALIASES = {'swimmer': 'mujoco/swimmer/medium-v0', 'pointmaze': 'D4RL/pointmaze/umaze-v2'}
D4RL_TASKS = {'halfcheetah': 'HalfCheetah-v4', 'hopper': 'Hopper-v4', 'walker2d': 'Walker2d-v4'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def flatten_obs(obs):
    if isinstance(obs, dict):
        # achieved_goal repeats position; desired_goal is necessary to make the goal task Markov.
        return np.concatenate([obs['observation'], obs['desired_goal']], axis=-1).astype(np.float32)
    return np.asarray(obs, dtype=np.float32)


def returns_to_go(rewards, terminals, episode_ends, discount):
    out = np.empty_like(rewards, dtype=np.float32)
    tail = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        if episode_ends[i]:
            tail = 0.0
        tail = float(rewards[i]) + discount * (1 - float(terminals[i])) * tail
        out[i] = tail
    return out


@dataclass
class Dataset:
    arrays: dict
    episode_ends: np.ndarray
    metadata: dict

    def __len__(self):
        return len(self.arrays['rewards'])

    def with_returns(self, discount):
        self.arrays['mc_returns'] = returns_to_go(self.arrays['rewards'].reshape(-1),
            self.arrays['terminals'].reshape(-1), self.episode_ends, discount)[:, None]
        return self


def _minari(dataset_id, cache):
    import os
    os.environ['MINARI_DATASETS_PATH'] = str(cache / 'minari')
    import minari
    # Register native Gymnasium-Robotics entry points before restoring the recorded EnvSpec.
    import gymnasium_robotics  # noqa: F401
    dataset = minari.load_dataset(dataset_id, download=True)
    chunks = {k: [] for k in ['observations', 'actions', 'rewards', 'next_observations', 'terminals']}
    ends = []
    for episode in dataset.iterate_episodes():
        obs = flatten_obs(episode.observations)
        n = len(episode.actions)
        if len(obs) != n + 1:
            raise ValueError('Minari episode requires T+1 observations for T transitions')
        chunks['observations'].append(obs[:-1])
        chunks['next_observations'].append(obs[1:])
        chunks['actions'].append(np.asarray(episode.actions, dtype=np.float32))
        chunks['rewards'].append(np.asarray(episode.rewards, dtype=np.float32).reshape(-1, 1))
        chunks['terminals'].append(np.asarray(episode.terminations, dtype=np.float32).reshape(-1, 1))
        boundary = np.asarray(episode.terminations | episode.truncations, dtype=bool).copy()
        boundary[-1] = True  # Keep storage episode boundaries, including partial trajectories.
        ends.append(boundary)
    arrays = {k: np.concatenate(v) for k, v in chunks.items()}
    train_env = dataset.recover_environment(eval_env=False)
    eval_env = dataset.recover_environment(eval_env=True)
    files = sorted((cache / 'minari' / dataset_id).rglob('*.hdf5'))
    # Minari's root may be resolved on import; record the actual storage path as well.
    spec = train_env.spec
    stored_metadata = dataset.storage.metadata
    metadata = dict(dataset_id=dataset_id, backend='minari', env_id=spec.id,
                    env_spec=json.loads(spec.to_json()), eval_env_spec=json.loads(eval_env.spec.to_json()),
                    dataset_files={str(p): sha256(p) for p in files},
                    observation_encoding='observation,desired_goal' if isinstance(train_env.observation_space,
                        __import__('gymnasium').spaces.Dict) else 'observation',
                    ref_min_score=stored_metadata.get('ref_min_score'),
                    ref_max_score=stored_metadata.get('ref_max_score'))
    return Dataset(arrays, np.concatenate(ends), metadata), train_env, eval_env


def _d4rl(dataset_id, cache, backend):
    import h5py
    domain, quality, version = dataset_id.split('-', 1)[0], dataset_id.rsplit('-', 1)[0].split('-', 1)[1], dataset_id.rsplit('-', 1)[1]
    if domain not in D4RL_TASKS or quality not in ('medium', 'medium-replay', 'expert') or version != 'v2':
        raise ValueError('D4RL support: {halfcheetah,hopper,walker2d}-{medium,medium-replay,expert}-v2')
    filename = dataset_id.replace(domain + '-', domain + '_', 1).replace('medium-replay', 'medium_replay') + '.hdf5'
    local = Path.home() / '.d4rl' / 'datasets' / filename
    path = local if local.is_file() else cache / 'd4rl' / filename
    url = 'https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/' + filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.partial')
        try:
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    with h5py.File(path, 'r') as f:
        obs = f['observations'][:].astype(np.float32)
        actions, rewards = f['actions'][:].astype(np.float32), f['rewards'][:].astype(np.float32)
        terminals = f['terminals'][:].astype(bool)
        if 'timeouts' in f:
            timeouts = f['timeouts'][:].astype(bool)
        else:
            timeouts = np.zeros(len(obs), bool)
            episode_step = 0
            for i in range(len(obs)):
                timeouts[i] = episode_step == 999
                if timeouts[i]:
                    episode_step = 0  # qlearning_dataset skips this row without incrementing.
                else:
                    if terminals[i]: episode_step = 0
                    episode_step += 1
        # D4RL qlearning_dataset defaults: remove timeout transitions and omit the last row.
        valid = np.flatnonzero(~timeouts[:-1])
        next_obs = obs[valid + 1]
        arrays = dict(observations=obs[valid], actions=actions[valid], rewards=rewards[valid, None],
                      next_observations=next_obs.astype(np.float32), terminals=terminals[valid, None].astype(np.float32))
        ends = terminals[valid] | timeouts[valid]
        ends[:-1] |= valid[1:] != valid[:-1] + 1
        ends[-1] = True
    if backend == 'legacy':
        try:
            import gym
            import d4rl  # noqa: F401
        except ImportError as e:
            raise RuntimeError('Install the repository root requirements.txt for original D4RL on a supported host. '
                'Use --backend gymnasium explicitly for a documented v4 simulator port; no automatic substitution.') from e
        train_env, eval_env = gym.make(dataset_id), gym.make(dataset_id)
    elif backend == 'gymnasium':
        import gymnasium as gym
        train_env, eval_env = gym.make(D4RL_TASKS[domain]), gym.make(D4RL_TASKS[domain])
    else:
        raise ValueError('D4RL backend must be legacy or gymnasium')
    references = {'halfcheetah': (-280.178953, 12135.0), 'hopper': (-20.272305, 3234.3), 'walker2d': (1.629008, 4592.3)}
    lo, hi = references[domain]
    metadata = dict(dataset_id=dataset_id, backend=backend, env_id=train_env.spec.id,
                    dataset_files={str(path): sha256(path)}, dataset_url=url,
                    env_spec=str(train_env.spec), eval_env_spec=str(eval_env.spec),
                    ref_min_score=lo, ref_max_score=hi, observation_encoding='observation')
    return Dataset(arrays, ends, metadata), train_env, eval_env


def load(dataset_id, cache='data', backend='legacy'):
    dataset_id = ALIASES.get(dataset_id, dataset_id)
    cache = Path(cache).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if '/' in dataset_id:
        result = _minari(dataset_id, cache)
    else:
        result = _d4rl(dataset_id, cache, backend)
    dataset, train_env, eval_env = result
    arrays = dataset.arrays
    n = len(dataset)
    for key, value in arrays.items():
        if len(value) != n or not np.isfinite(value).all():
            raise ValueError(f'Invalid dataset field {key}')
    if arrays['observations'].shape != arrays['next_observations'].shape:
        raise ValueError('State and next-state shapes disagree')
    if not np.allclose(train_env.action_space.low, -1) or not np.allclose(train_env.action_space.high, 1):
        raise ValueError('These public algorithms assume actions in [-1,1]; explicit rescaling required')
    dataset.metadata['transitions'] = n
    return result


def reset(env, seed=None):
    try:
        out = env.reset(seed=seed)
    except TypeError:
        if seed is not None:
            env.seed(seed)
        out = env.reset()
    return flatten_obs(out[0] if isinstance(out, tuple) else out)


def step(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
    else:
        obs, reward, done, info = out
        truncated = bool(info.get('TimeLimit.truncated', False))
        terminated = bool(done and not truncated)
    return flatten_obs(obs), float(reward), bool(terminated), bool(truncated), info
