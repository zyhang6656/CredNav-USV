"""Train Hetero-PPO or export its selected checkpoint."""
from scripts.common.training import run


def main():
    run("hetero_ppo", __doc__)


if __name__ == "__main__":
    main()
