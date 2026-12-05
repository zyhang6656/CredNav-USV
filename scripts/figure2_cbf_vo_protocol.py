"""Fail-closed protocol helpers for the Figure 2 CBF-VO comparison."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ARTIFACT_SUFFIXES = (
    "_episodes.csv",
    "_steps.csv",
    "_summary.json",
    "_resolved_config.json",
)
HIGH_PRIORITY_CLASS = 0x00000080
P_CORE_AFFINITY_MASK = 0x0000FFFF


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_contract(repo: Path, path: Path | None = None) -> dict[str, Any]:
    repo = Path(repo).resolve()
    target = path or repo / "configs/evaluation/figure2_cbf_vo_comparison_contract.json"
    return json.loads(Path(target).read_text(encoding="utf-8"))


def canonical_resolved(repo: Path, obs: int) -> Path:
    return Path(repo) / (
        "runs/corecbf_qp_obs3_10_full200_online_exact_20260810/canonical/"
        f"canonical_sources/obs{obs}/cbf_vo/obs{obs}_cbf_vo_full200_resolved_config.json"
    )


def assert_prefix_free(prefix: Path) -> None:
    existing = [Path(f"{prefix}{suffix}") for suffix in ARTIFACT_SUFFIXES]
    existing = [path for path in existing if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing prefix: {prefix}")


def _flatten_differences(before: Any, after: Any, prefix: str) -> set[str]:
    if isinstance(before, dict) and isinstance(after, dict):
        differences: set[str] = set()
        for key in sorted(set(before) | set(after)):
            child = f"{prefix}.{key}" if prefix else str(key)
            if key not in before or key not in after:
                differences.add(child)
            else:
                differences.update(_flatten_differences(before[key], after[key], child))
        return differences
    return set() if before == after else {prefix}


def dotted_diff(before: dict[str, Any], after: dict[str, Any]) -> set[str]:
    return _flatten_differences(before, after, "")


def difference_is_allowed(path: str, allowed: set[str]) -> bool:
    return any(path == item or path.startswith(f"{item}.") for item in allowed)


def _require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {actual}")


def build_eval_command(
    repo: Path,
    python: Path,
    prefix: Path,
    obs: int,
    map_start: int,
    episodes: int,
    identity: str = "variant",
    execution_mode: str | None = None,
) -> list[str]:
    repo = Path(repo).resolve()
    if obs not in range(3, 11):
        raise ValueError("obs must be in 3..10")
    if episodes <= 0 or map_start < 0 or map_start + episodes > 200:
        raise ValueError("map range must stay within 0..199 and episodes must be positive")
    if identity not in {"variant", "final"}:
        raise ValueError(f"unknown identity: {identity}")

    contract = load_contract(repo)
    source_path = canonical_resolved(repo, obs)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    checkpoint = Path(source["checkpoint"])
    vec_normalize = Path(source["vec_normalize"])
    _require_hash(checkpoint, contract["checkpoint_sha256"], "checkpoint")
    _require_hash(vec_normalize, contract["vec_normalize_sha256"], "VecNormalize")

    env = source["env_kwargs"]
    config = repo / (
        f"configs/evaluation/obs{obs}_paired_standard_t1024_online_latency.yaml"
        if obs >= 7
        else "configs/evaluation/cbf_vo_obs6.yaml"
    )
    if not config.is_file():
        raise FileNotFoundError(config)
    scenario = Path(source["scenario_dir"])
    cache = Path(source["cache_dir"])
    if not scenario.is_dir():
        raise FileNotFoundError(scenario)
    if not cache.is_dir():
        raise FileNotFoundError(cache)

    if execution_mode is None:
        execution_mode = "precomputed" if identity == "variant" else "online_exact"
    if execution_mode not in {"precomputed", "online_exact"}:
        raise ValueError(f"unknown execution mode: {execution_mode}")
    command = [
        str(python),
        "scripts/eval_transfer.py",
        "--config",
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--vec-normalize",
        str(vec_normalize),
        "--scenario-dir",
        str(scenario),
        "--label",
        Path(prefix).name,
        "--output-dir",
        str(Path(prefix).parent),
        "--episodes",
        str(episodes),
        "--map-start",
        str(map_start),
        "--seed",
        "0",
        "--device",
        "cpu",
        "--cache-mode",
        "read_strict",
        "--cache-dir",
        str(cache),
        "--filter-execution-mode",
        execution_mode,
        "--civo-enable",
        "--civo-shield",
        "--civo-shield-method",
        "cbf_vo",
        "--civo-shield-gate-mode",
        str(env["civo_shield_gate_mode"]),
        "--vo-cbf-alpha-vo",
        str(env["vo_cbf_alpha_vo"]),
        "--vo-cbf-alpha-c",
        str(env["vo_cbf_alpha_c"]),
        "--vo-cbf-k-u",
        "2.0",
        "--vo-cbf-k-vo",
        "50.0",
        "--corecbf-variant",
        "deterministic",
        "--corecbf-colregs-reference-scale",
        str(env["corecbf_colregs_reference_scale"]),
    ]
    if identity == "variant":
        command.extend(("--actuator-tau-u-dot-max", "53.5"))
    return command


def configure_timing_process() -> dict[str, int | str]:
    if os.name != "nt":
        raise RuntimeError("controlled timing requires Windows")
    kernel32 = ctypes.windll.kernel32
    process = kernel32.GetCurrentProcess()
    if not kernel32.SetPriorityClass(process, HIGH_PRIORITY_CLASS):
        raise ctypes.WinError()
    if not kernel32.SetProcessAffinityMask(process, P_CORE_AFFINITY_MASK):
        raise ctypes.WinError()
    priority = int(kernel32.GetPriorityClass(process))
    process_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if not kernel32.GetProcessAffinityMask(
        process, ctypes.byref(process_mask), ctypes.byref(system_mask)
    ):
        raise ctypes.WinError()
    if priority != HIGH_PRIORITY_CLASS or process_mask.value != P_CORE_AFFINITY_MASK:
        raise RuntimeError(
            "timing controls did not read back as High priority and CPUs 0-15"
        )
    return {
        "process_priority": "High",
        "process_priority_class": priority,
        "processor_affinity_decimal": process_mask.value,
        "processor_affinity_logical_processors": "0-15",
    }
