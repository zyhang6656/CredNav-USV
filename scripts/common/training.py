"""Common training and checkpoint export for the five learning methods."""
import argparse
import json
import shutil
import sys
from pathlib import Path

from simple_boat.nonuniform import baseline_queue
from simple_boat.nonuniform.vo_shaping import multiseed
from simple_boat.nonuniform.vo_shaping.selection import select_checkpoint


def publish(files, directory):
    directory.mkdir(parents=True, exist_ok=True)
    names = {"checkpoint": "policy" + files["checkpoint"].suffix, "vec_normalize":"vecnormalize.pkl", "validation_log":"validation.csv"}
    for key, path in files.items():
        shutil.copyfile(path, directory/names[key])


def run(method, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("command", choices=["train", "select"])
    parser.add_argument("--seed", choices=range(5), type=int, default=0)
    parser.add_argument("--model-output", type=Path, default=Path("trained_models"))
    args = parser.parse_args()
    seed = args.seed
    if method in baseline_queue.BUDGET:
        steps = baseline_queue.BUDGET[method]
        if args.command == "train":
            folder = Path("runs/configs")
            folder.mkdir(parents=True,exist_ok=True)
            baseline_queue.train(method,seed,steps,folder,False)
        else:
            files = baseline_queue.artifacts(method,baseline_queue.RUNS/f"{method}_seed{seed}",steps)
            for file in files.values():
                if not file.is_file():
                    raise FileNotFoundError(file)
            publish(files, args.model_output/method/f"seed{seed}")
    elif args.command == "select":
        selection = select_checkpoint(multiseed.run_dir(method,seed))
        publish({key: Path(selection[key]) for key in ("checkpoint","vec_normalize","validation_log")}, args.model_output/method/f"seed{seed}")
        print(json.dumps(selection,indent=2))
    elif seed:
        multiseed.prepare()
        multiseed.train_one(method,seed)
    else:
        from simple_boat.nonuniform.vo_shaping import train, train_variants
        sys.argv = [sys.argv[0],"--config",str(multiseed.canonical(method)),"--seed","0","--no-tensorboard"]
        if method == "cwvl":
            train.base.validate_data_counts = train_variants.fast_validate_data_counts
            train.base.validate_cache_audits = train_variants.fast_validate_cache_audits
            train.main()
        else:
            train_variants.main()
