"""Train Lag-U or export its selected checkpoint."""
from scripts.common.training import run


def main():
    run("lag_u", __doc__)


if __name__ == "__main__":
    main()
