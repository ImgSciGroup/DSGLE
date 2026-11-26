"""Command-line training entry point; run `python train.py --help`."""

from dsgle.config import parse_train_args


def main(argv=None):
    config = parse_train_args(argv)
    from dsgle.engine.training import run_training

    run_training(config)


if __name__ == "__main__":
    main()
