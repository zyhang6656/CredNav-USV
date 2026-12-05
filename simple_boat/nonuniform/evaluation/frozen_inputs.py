"""Frozen maps, policies and settings for nonuniform evaluations."""

import json
from pathlib import Path

from .records import sha256

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/nonuniform/frozen_evaluation"
POLICIES = ROOT / "simple_boat/assets/nonuniform_policies"
MAP_ROOT = ROOT / "simple_boat/assets/nonuniform_otter_v1"
RESULT_ROOT = ROOT / "results/nonuniform_otter_v1"
ARM_NAMES = ("ppo", "hetero_ppo", "cwvl", "cbf_vo")


def load_frozen_config(count, method):
    path = CONFIGS / f"obs{count}_{method}.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def resolve_arms(count=3):
    """Use retained seed0 best models, not best-on-new-map selection."""
    if count not in range(3, 11):
        raise ValueError("obstacle count must be 3..10")
    expected = json.loads((CONFIGS / "policy_hashes.json").read_text(encoding="utf-8"))
    arms = {}
    for name in ARM_NAMES:
        config_source, source = load_frozen_config(
            count, "cbf_vo" if name == "cbf_vo" else "common"
        )
        kwargs = source["env_kwargs"]
        kwargs.update(
            scenario_dir=str(MAP_ROOT / f"obs{count}"),
            kf_cache_dir=str(RESULT_ROOT / "ekf_cache" / f"obs{count}"),
        )
        policy = POLICIES / ("cwvl" if name == "cbf_vo" else name)
        checkpoint = policy / "best_model.zip"
        vn = policy / "vec_normalize_best.pkl"
        if not checkpoint.is_file() or not vn.is_file():
            raise FileNotFoundError(
                f"missing frozen artifacts for {name}: {checkpoint}, {vn}"
            )
        arms[name] = dict(
            checkpoint=str(checkpoint),
            vec_normalize=str(vn),
            checkpoint_sha256=sha256(checkpoint),
            vec_normalize_sha256=sha256(vn),
            env_kwargs=kwargs,
            config_source=str(config_source),
            config_source_sha256=sha256(config_source),
            training_seed=0,
            checkpoint_selection="retained seed0 best_model; fixed before new-map evaluation",
        )
        for key, path in (("checkpoint", checkpoint), ("vec_normalize", vn)):
            if (
                arms[name][key + "_sha256"]
                != expected[path.relative_to(POLICIES).as_posix()]
            ):
                raise ValueError(f"Frozen policy artifact changed: {path}")
    return arms
