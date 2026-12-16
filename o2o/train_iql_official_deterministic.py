"""Offline deterministic IQL through the common corrupted-data protocol."""
import train
from train_riql_official import OfficialReplay
from algorithms.iql_official_deterministic import OfficialIQL, official_iql_config


def main():
    args = train.parser().parse_args()
    if args.method != 'iql' or args.phase != 'offline':
        raise ValueError('This entrypoint requires --method iql --phase offline')
    train.IQL = OfficialIQL
    train.standard_iql_config = official_iql_config
    train.Replay = OfficialReplay
    train.run(args)


if __name__ == '__main__':
    main()
