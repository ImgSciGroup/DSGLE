"""Command-line evaluation entry point; run `python test.py --help`."""

from dsgle.config import parse_test_args


def main(argv=None):
    config = parse_test_args(argv)
    from dsgle.engine.evaluation import run_evaluation

    run_evaluation(config)


if __name__ == "__main__":
    main()
