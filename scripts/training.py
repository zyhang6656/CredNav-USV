"""Prepare train/validation caches, train one method and select its checkpoint."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from simple_boat.nonuniform import baseline_queue
from simple_boat.nonuniform.vo_shaping import multiseed
from simple_boat.nonuniform.vo_shaping.selection import select_checkpoint


def publish(files, directory):
    directory.mkdir(parents=True, exist_ok=True)
    names = {"checkpoint": "policy" + files["checkpoint"].suffix, "vec_normalize":"vecnormalize.pkl", "validation_log":"validation.csv"}
    for key, path in files.items():
        shutil.copyfile(path, directory/names[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["cache", "train", "select", "maps"])
    parser.add_argument("--method", choices=[*multiseed.ALGOS, *baseline_queue.BUDGET], default="cwvl")
    parser.add_argument("--seed", choices=range(5), type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--map-prefix", default="")
    parser.add_argument("--output", type=Path, default=Path("regenerated"))
    parser.add_argument("--model-output", type=Path, default=Path("trained_models"))
    args = parser.parse_args()
    method, seed = args.method, args.seed
    if args.command == "maps":
        from simple_boat.nonuniform.generate_maps import generate_map
        with Path("data/map_generation.csv").open(newline="") as stream:
            entries = [r for r in csv.DictReader(stream) if r["map"].startswith(args.map_prefix)]
        if not entries:
            parser.error("No maps matched the prefix")
        for row in entries:
            generate_map(row["template"], args.output / row["map"], **{k:int(row[k]) for k in ("seed","steps","max_attempts","max_scene_attempts")})
    elif args.command == "cache":
        config_path = multiseed.canonical("ppo")
        config = yaml.safe_load(config_path.read_bytes())
        groups = [(s["scenario_dir"],s["kf_cache_dir"]) for s in config["data"]["train_sources"]]
        groups.append((config["data"]["eval_scenario_dir"],config["cache"]["kf_cache_dir"]))
        for maps, cache in groups:
            base = [sys.executable,"-m","simple_boat.nonuniform.training.prepare_cache","--config",str(config_path),"--scenario-dir",maps,"--cache-dir",cache,"--all-binned-candidates","--workers",str(args.workers)]
            subprocess.run(base, check=True)
            subprocess.run(base+["--cache-mode","read_strict","--audit-output",str(Path(cache)/"strict_audit.json")],check=True)
    elif method in baseline_queue.BUDGET:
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


if __name__ == "__main__":
    main()
