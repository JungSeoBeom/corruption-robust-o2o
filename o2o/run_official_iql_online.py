"""SAC/TD3 handoff from the RIQL authors' deterministic IQL baseline."""
from __future__ import annotations

import torch

import run_riql_sac_newdata as online
from train import _load_checkpoint


def official_iql_prepare(args, *, validate_source_online_replay=True):
    del validate_source_online_replay
    state = _load_checkpoint(args)
    cfg = dict(state['agent']['cfg'])
    if (cfg.get('implementation') != 'iql_official_deterministic'
            or cfg.get('deterministic_policy') is not True
            or state['config'].get('method') != 'iql'):
        raise ValueError('Expected a deterministic official IQL offline checkpoint')
    cfg.update(online_steps=args.online_steps, initial_collection_steps=args.warmup_steps,
               replay_sampling='with_replacement', updates_before_transition=False,
               updates_per_step=1, pretrained_actor='official_deterministic_tanh',
               sac_initial_log_std=0.,
               checkpoint_handoff='deterministic_mean_and_twin_critics')
    return cfg, state['config']['offline_corruption'], state


def convert_model(model):
    """Put official IQL's two Linear MLPs into the online ensemble layout."""
    converted = {}
    for index in (0, 2, 4):
        actor_dst = f'actor.net.{index}' if index < 4 else 'actor.mean_linear'
        for field in ('weight', 'bias'):
            value = model[f'actor.net.net.{index}.{field}']
            if not torch.isfinite(value).all():
                raise ValueError('Invalid actor parameter')
            converted[f'{actor_dst}.{field}'] = value
            for prefix in ('critic', 'target_critic'):
                members = [model[f'{prefix}.q{i}.net.{index}.{field}'] for i in (1, 2)]
                if not all(torch.isfinite(member).all() for member in members):
                    raise ValueError('Invalid critic parameter')
                converted[f'{prefix}.critic.{index}.{field}'] = (
                    torch.stack([member.T for member in members]) if field == 'weight'
                    else torch.stack(members).unsqueeze(1))
    converted['actor.log_std'] = torch.zeros_like(converted['actor.mean_linear.bias'])
    return converted


class OfficialIQLSAC(online.RIQLSAC):
    def load_iql(self, model):
        super().load_riql(convert_model(model))
        self.cfg.update(pretrained_actor='official_deterministic_tanh', sac_initial_log_std=0.,
                        checkpoint_handoff='deterministic_mean_and_twin_critics')


class OfficialIQLTD3(online.RIQLTD3):
    def load_iql(self, model):
        super().load_riql(convert_model(model))
        self.cfg.update(pretrained_actor='official_deterministic_tanh',
                        checkpoint_handoff='deterministic_mean_and_twin_critics')


def run(args):
    if args.offline_algorithm != 'iql':
        raise ValueError('Only official deterministic IQL is accepted')
    online.prepare = official_iql_prepare
    online.RIQLSAC = OfficialIQLSAC
    online.RIQLTD3 = OfficialIQLTD3
    return online.run(args)


if __name__ == '__main__':
    try:
        run(online.parser().parse_args())
    except ValueError as error:
        raise SystemExit(str(error)) from error
