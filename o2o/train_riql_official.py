"""Run deterministic official RIQL offline with the existing data protocol.

Retains the standard checkpoint and output format for later SAC/TD3 handoff.
"""
import numpy as np
import torch
import train
from algorithms.riql_official import OfficialRIQL, official_config


class OfficialReplay(train.Replay):
    def sample(self, n, device='cpu', sampler='numpy'):
        if sampler != 'numpy_global':
            return super().sample(n, device, sampler)
        indices = np.random.randint(0, self.size, size=n)
        return {key: torch.as_tensor(value[indices], device=device)
                for key, value in self.data.items()}


def main():
    args = train.parser().parse_args()
    if args.method != 'riql_direct' or args.phase != 'offline':
        raise ValueError('This entrypoint only supports --method riql_direct --phase offline')
    train.RIQL = OfficialRIQL
    train.resolved_config = official_config
    train.Replay = OfficialReplay
    train.run(args)


if __name__ == '__main__':
    main()
