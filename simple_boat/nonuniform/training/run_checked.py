"""Run the audited trainer with the isolated, long-key-safe evaluation logger."""

import runpy


def main():
    import simple_boat.envs.eval_callback as callbacks
    from simple_boat.nonuniform.training.eval_callback import DetailedEvalCallback

    # Only this process sees the replacement; frozen source files stay untouched.
    callbacks.DetailedEvalCallback = DetailedEvalCallback
    runpy.run_module("simple_boat.nonuniform.training.train", run_name="__main__")


if __name__ == "__main__":
    main()
