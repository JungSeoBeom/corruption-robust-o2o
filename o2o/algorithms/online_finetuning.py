"""Shared CLI selection for the pretrained-policy online runners."""
from __future__ import annotations

import math


def add_online_arguments(parser):
    parser.add_argument('--online-algorithm', choices=('sac', 'td3'), default='sac',
                        help='Online learner initialized from the offline checkpoint (default: sac)')
    parser.add_argument('--td3-policy-noise', type=float, default=.2,
                        help='TD3 target-policy smoothing standard deviation in [-1,1] action units')
    parser.add_argument('--td3-noise-clip', type=float, default=.5,
                        help='TD3 target-policy noise clipping magnitude')
    parser.add_argument('--td3-policy-freq', type=int, default=2,
                        help='TD3 actor and both target update interval in critic updates')
    parser.add_argument('--td3-exploration-noise', type=float, default=.1,
                        help='TD3 rollout Gaussian noise standard deviation; evaluation has no noise')


def online_configuration(args):
    """Validate before checkpoint/data I/O and return learner-specific overrides."""
    algorithm = getattr(args, 'online_algorithm', 'sac')
    if algorithm not in ('sac', 'td3'):
        raise ValueError('online_algorithm must be sac or td3')
    if algorithm == 'sac':
        return algorithm, {}
    if args.mode == 'arb':
        raise ValueError('TD3 does not support --mode arb: a deterministic policy has no '
                         'SAC action log-density; use retained, wsrl, oracle_mask, linear or balanced')
    cfg = dict(policy_noise=getattr(args, 'td3_policy_noise', .2),
               noise_clip=getattr(args, 'td3_noise_clip', .5),
               policy_freq=getattr(args, 'td3_policy_freq', 2),
               exploration_noise=getattr(args, 'td3_exploration_noise', .1))
    for key in ('policy_noise', 'noise_clip', 'exploration_noise'):
        value = cfg[key]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'TD3 {key} must be finite and nonnegative')
    if type(cfg['policy_freq']) is not int or cfg['policy_freq'] < 1:
        raise ValueError('TD3 policy_freq must be a positive integer')
    return algorithm, cfg
