"""Online SAC/TD3 from the deterministic official-RIQL offline checkpoint.

The official tanh actor maps exactly to the online deterministic mean; SAC's
new state-independent log standard deviation starts at zero. Its stochastic
rollout therefore differs from the original deterministic offline policy.
Both online algorithms take the first two offline critics and their targets;
online optimizers and SAC temperature start fresh. Replay, clean environment,
normalization and warmup are the same as the existing new-data runner.
"""
from __future__ import annotations

import torch

import run_riql_sac_newdata as online
from train import _load_checkpoint


def official_prepare(args, *, validate_source_online_replay=True):
    """Load the separate official checkpoint without invoking RPEX's resolver."""
    del validate_source_online_replay
    state = _load_checkpoint(args)
    cfg = dict(state['agent']['cfg'])
    if (cfg.get('implementation') != 'riql_official_deterministic'
            or cfg.get('deterministic_policy') is not True
            or state['config'].get('method') != 'riql_direct'):
        raise ValueError('Expected an official deterministic RIQL offline checkpoint')
    corruption = state['config']['offline_corruption']
    cfg.update(online_steps=args.online_steps, initial_collection_steps=args.warmup_steps,
               replay_sampling='with_replacement', updates_before_transition=False,
               updates_per_step=1, official_riql_handoff=True,
               pretrained_actor='official_deterministic_tanh',
               sac_initial_log_std=0.,
               checkpoint_handoff='deterministic_mean_and_first_two_critic_members')
    return cfg, corruption, state


def convert_official_model(model):
    """Translate official Sequential layer names to the existing online models."""
    converted = {key: value for key, value in model.items() if not key.startswith('actor.')}
    expected = {f'actor.net.net.{index}.{field}' for index in (0, 2, 4)
                for field in ('weight', 'bias')}
    actual = {key for key in model if key.startswith('actor.')}
    if actual != expected:
        raise ValueError('Unsupported official deterministic RIQL actor layout')
    for index in (0, 2, 4):
        destination = f'actor.net.{index}' if index < 4 else 'actor.mean_linear'
        for field in ('weight', 'bias'):
            value = model[f'actor.net.net.{index}.{field}']
            if not torch.is_tensor(value) or not torch.isfinite(value).all():
                raise ValueError('Invalid official actor parameter')
            converted[f'{destination}.{field}'] = value
    converted['actor.log_std'] = torch.zeros_like(converted['actor.mean_linear.bias'])
    return converted


class OfficialRIQLSAC(online.RIQLSAC):
    def load_riql(self, model):
        super().load_riql(convert_official_model(model))
        self.cfg.update(pretrained_actor='official_deterministic_tanh',
                        sac_initial_log_std=0.,
                        checkpoint_handoff='deterministic_mean_and_first_two_critic_members')


class OfficialRIQLTD3(online.RIQLTD3):
    def load_riql(self, model):
        super().load_riql(convert_official_model(model))
        self.cfg.update(pretrained_actor='official_deterministic_tanh',
                        checkpoint_handoff='deterministic_mean_and_first_two_critic_members')


def run(args):
    if args.offline_algorithm != 'riql':
        raise ValueError('Only official deterministic RIQL is accepted')
    online.prepare = official_prepare
    online.RIQLSAC = OfficialRIQLSAC
    online.RIQLTD3 = OfficialRIQLTD3
    return online.run(args)


if __name__ == '__main__':
    try:
        run(online.parser().parse_args())
    except ValueError as error:
        raise SystemExit(str(error)) from error
