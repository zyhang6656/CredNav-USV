"""Train DRL-VO or export its selected checkpoint."""
from scripts.common.training import run


def main():
    run("drl_vo", __doc__)


if __name__ == "__main__":
    main()
