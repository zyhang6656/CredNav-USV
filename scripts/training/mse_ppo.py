"""Train MSE-PPO or export its selected checkpoint."""
from scripts.common.training import run


def main():
    run("ppo", __doc__)


if __name__ == "__main__":
    main()
