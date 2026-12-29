"""Generate maps or prepare training and validation caches."""
import argparse
import csv
import subprocess
import sys
from uuid import uuid4
from pathlib import Path

import yaml
from simple_boat.nonuniform.vo_shaping import multiseed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["cache", "maps"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--map-prefix", default="")
    parser.add_argument("--output", type=Path, default=Path("regenerated"))
    args = parser.parse_args()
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
            audit = Path(cache) / "strict_audit.json"
            pending = audit.with_name(f".audit-{uuid4().hex}.json")
            subprocess.run(base + ["--cache-mode", "read_strict", "--audit-output", str(pending)], check=True)
            pending.replace(audit)


if __name__ == "__main__":
    main()
