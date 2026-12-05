"""Build publication figures for the formal CoReCBF-QP/CBF-VO comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_helpers import load_scenario_into_env
from simple_boat.envs.usv_env_minimal import USVEnvMinimal


CWVL_COLOR = "#484878"
CBF_COLOR = "#7884B4"
CORE_COLOR = "#C96573"
GAIN_COLOR = "#2E8B57"
NEUTRAL_COLOR = "#737373"
OWNSHIP_COLOR = "#D13F32"
BOAT_LENGTH_FRACTION = 0.08
BOAT_LABEL_FONT_SIZE = 4.2
APPROVED_CASE_OBSTACLES = 10
APPROVED_CASE_MAP = "eval10_paired_standard_t1024_obs10_191.npz"
APPROVED_CASE_SEED = 191
FIGURE1_OBSTACLE_COUNTS = (3, 4, 5, 6, 7, 8, 9, 10)
FIGURE1_CANONICAL_RELATIVE = Path(
    "runs/corecbf_qp_obs3_10_full200_online_exact_20260810/canonical"
)
FIGURE1_LATENCY_RELATIVE = Path(
    "runs/corecbf_qp_latency_obs3_10_20maps_highp_pcores_r2_20260811"
)
FINAL_SOURCE_CONTRACT_RELATIVE = Path(
    "configs/evaluation/final_cbf_source_contract.json"
)
FIGURE1_OUTPUT_RELATIVE = Path(
    "Draft/2_0Trust__Geometry__and_Rules/asset/CoReCBFqp"
)
FIGURE1_STEM = "figure1_overall_performance_obs3_10"
FIGURE2_STEM = "figure2_case"
FIGURE2_SOURCE_RELATIVE = Path(
    "Draft/Credibility-Aware Learning and Control for Safe USV Navigation under "
    "Perception Uncertainty/asset/CoReCBFqp"
)
CONTROL_PERIOD_MS = 100.0
FIGURE1_METHOD_KEYS = {
    "cwvl": "cwvl",
    "cbf_vo": "cbf_vo",
    "corecbf": "full_corecbf",
}
OBSTACLE_COLORS = (
    "#147D92",
    "#E07A1F",
    "#6F4E9C",
    "#2A9D6F",
    "#B64A35",
    "#C04F83",
    "#3E6FB0",
    "#6B8E23",
    "#8B6654",
    "#5E6D78",
    "#8F5D78",
    "#3C8D8D",
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})


def _episode_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["map"]), int(row["seed"])


def paired_success_counts(
    comparator_rows: list[dict[str, Any]],
    corecbf_rows: list[dict[str, Any]],
) -> dict[str, int]:
    comparator_keys = [_episode_key(row) for row in comparator_rows]
    core_keys = [_episode_key(row) for row in corecbf_rows]
    if comparator_keys != core_keys:
        raise ValueError("comparator and CoReCBF episode keys must match in order")
    comparator = np.asarray([
        int(row["strict_success"]) for row in comparator_rows
    ])
    core = np.asarray([int(row["strict_success"]) for row in corecbf_rows])
    if comparator.size == 0:
        raise ValueError("paired episode rows must not be empty")
    return {
        "episodes": int(comparator.size),
        "core_only_success": int(np.sum((comparator == 0) & (core == 1))),
        "comparator_only_success": int(
            np.sum((comparator == 1) & (core == 0))
        ),
        "both_success": int(np.sum((comparator == 1) & (core == 1))),
        "both_failure": int(np.sum((comparator == 0) & (core == 0))),
    }


def trajectory_quality(
    steps: list[dict[str, Any]],
    *,
    trim_steps: int = 10,
    reverse_fraction_limit: float = 0.01,
    stall_fraction_limit: float = 0.05,
    chatter_fraction_limit: float = 0.15,
    reverse_speed: float = -0.05,
    stall_speed: float = 0.05,
    yaw_flip_amplitude: float = 0.25,
    dt: float = 0.1,
    longest_reverse_limit_s: float = 0.5,
    longest_stall_limit_s: float = 1.0,
) -> dict[str, float | int | bool]:
    if not steps:
        raise ValueError("trajectory steps must not be empty")
    surge = np.asarray([float(row["ship_u"]) for row in steps])
    sway = np.asarray([float(row.get("ship_v", 0.0)) for row in steps])
    yaw = np.asarray([float(row["action_yaw"]) for row in steps])
    if not np.all(np.isfinite(np.concatenate((surge, sway, yaw)))):
        raise ValueError("trajectory values must be finite")
    trimmed = (
        slice(trim_steps, -trim_steps)
        if trim_steps and len(steps) > 2 * trim_steps
        else slice(None)
    )
    speed = np.hypot(surge[trimmed], sway[trimmed])
    strong = np.abs(yaw) >= yaw_flip_amplitude
    sign_flips = (yaw[:-1] * yaw[1:] < 0.0) & strong[:-1] & strong[1:]
    reverse_fraction = float(np.mean(surge < reverse_speed))
    stall_fraction = float(np.mean(speed < stall_speed))
    chatter_fraction = float(np.mean(sign_flips)) if sign_flips.size else 0.0
    reverse = surge < reverse_speed
    stalled = np.hypot(surge, sway) < stall_speed

    def longest_run(values: np.ndarray) -> int:
        best = current = 0
        for value in values:
            current = current + 1 if bool(value) else 0
            best = max(best, current)
        return best

    interventions = np.asarray([
        _truthy(row.get("civo_shield_changed", False)) for row in steps
    ])
    intervention_segments = int(np.sum(
        interventions & ~np.r_[False, interventions[:-1]]
    ))
    longest_reverse_s = float(longest_run(reverse) * dt)
    longest_stall_s = float(longest_run(stalled) * dt)
    return {
        "reverse_fraction": reverse_fraction,
        "reverse_fraction_limit": float(reverse_fraction_limit),
        "stall_fraction": stall_fraction,
        "stall_fraction_limit": float(stall_fraction_limit),
        "chatter_fraction": chatter_fraction,
        "chatter_fraction_limit": float(chatter_fraction_limit),
        "avoidance_direction_changes": int(np.sum(sign_flips)),
        "intervention_segments": intervention_segments,
        "yaw_total_variation": float(np.sum(np.abs(np.diff(yaw)))),
        "longest_reverse_s": longest_reverse_s,
        "longest_reverse_limit_s": float(longest_reverse_limit_s),
        "longest_stall_s": longest_stall_s,
        "longest_stall_limit_s": float(longest_stall_limit_s),
        "eligible": bool(
            reverse_fraction <= reverse_fraction_limit
            and stall_fraction <= stall_fraction_limit
            and chatter_fraction <= chatter_fraction_limit
            and longest_reverse_s <= longest_reverse_limit_s
            and longest_stall_s <= longest_stall_limit_s
        ),
    }


def qualify_current_case(candidate: dict[str, Any]) -> dict[str, Any]:
    cwvl = candidate["cwvl_episode"]
    cbf = candidate["cbf_episode"]
    core = candidate["core_episode"]
    quality = candidate["core_quality"]
    if int(cwvl["collision"]) != 1:
        raise ValueError("CWVL must collide")
    if int(cbf["collision"]) != 1:
        raise ValueError("CBF-VO must collide")
    if int(core["strict_success"]) != 1:
        raise ValueError("CoReCBF-QP must achieve strict success")
    if any(int(row.get("controller_failure", 0)) for row in (cwvl, cbf, core)):
        raise ValueError("case must not contain a controller failure")
    if float(quality["longest_reverse_s"]) > 0.5:
        raise ValueError("continuous reverse exceeds 0.5 s")
    if float(quality["reverse_fraction"]) > 0.01:
        raise ValueError("reverse fraction exceeds 1%")
    if int(quality["intervention_segments"]) < 3:
        raise ValueError(
            "compound maneuver requires at least 3 intervention segments"
        )
    if float(candidate["speed_range_mps"]) < 0.5:
        raise ValueError("compound maneuver lacks speed modulation")
    if float(quality["yaw_total_variation"]) < 5.0:
        raise ValueError("compound maneuver lacks meaningful turning")
    return dict(candidate)


def select_representative_case(
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    eligible = [row for row in candidates if row["core_quality"]["eligible"]]
    if not eligible:
        raise ValueError("no trajectory candidate passes the quality criteria")
    fields = (
        "core_steps",
        "core_path_efficiency",
        "core_min_clearance",
    )
    centers = {
        field: float(median(float(row[field]) for row in eligible))
        for field in fields
    }
    centers["yaw_total_variation"] = float(median(
        float(row["core_quality"]["yaw_total_variation"])
        for row in eligible
    ))
    scales = {}
    for field, center in centers.items():
        values = (
            [float(row["core_quality"][field]) for row in eligible]
            if field == "yaw_total_variation"
            else [float(row[field]) for row in eligible]
        )
        scale = float(median(abs(value - center) for value in values))
        scales[field] = scale if scale > 0.0 else 1.0

    def score(row: dict[str, Any]) -> float:
        values = {
            **{field: float(row[field]) for field in fields},
            "yaw_total_variation": float(
                row["core_quality"]["yaw_total_variation"]
            ),
        }
        return float(sum(
            abs(values[field] - centers[field]) / scales[field]
            for field in centers
        ))

    selected = min(
        eligible,
        key=lambda row: (score(row), str(row["map"]), int(row["seed"])),
    ).copy()
    selected["representative_score"] = score(selected)
    return selected


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _repo_path(repo_root: Path, value: str | Path) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else Path(repo_root) / candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_final_cbf_source_contract(repo_root: Path) -> dict[str, Any]:
    path = Path(repo_root) / FINAL_SOURCE_CONTRACT_RELATIVE
    contract = json.loads(path.read_text(encoding="utf-8"))
    if contract.get("schema_version") != 1:
        raise ValueError("unsupported final CBF source contract schema")
    if contract.get("obstacles") != list(FIGURE1_OBSTACLE_COUNTS):
        raise ValueError("final CBF source contract must cover obs3-10")
    if contract.get("methods") != ["cwvl", "cbf_vo", "corecbf"]:
        raise ValueError("final CBF source contract methods are invalid")
    return contract


def _validate_controller_identity(
    resolved_path: Path,
    expected_hash: str,
    expected_identity: dict[str, Any],
    label: str,
) -> None:
    if not resolved_path.is_file():
        raise ValueError(f"{label} resolved config is missing: {resolved_path}")
    actual_hash = _sha256(resolved_path)
    if actual_hash != expected_hash:
        raise ValueError(
            f"{label} resolved config SHA-256 mismatch: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    env_kwargs = resolved.get("env_kwargs")
    if not isinstance(env_kwargs, dict):
        raise ValueError(f"{label} resolved config has no env_kwargs")
    for field, expected in expected_identity.items():
        actual = env_kwargs.get(field)
        if actual != expected:
            raise ValueError(
                f"{label} identity field {field} mismatch: "
                f"expected {expected!r}, got {actual!r}"
            )


def validate_final_cbf_sources(
    repo_root: Path, contract: dict[str, Any]
) -> dict[str, Any]:
    repo_root = Path(repo_root).resolve()
    obstacles = tuple(contract["obstacles"])
    expected_performance_keys = {
        (obs, method)
        for obs in obstacles
        for method in contract["methods"]
    }
    performance_root = _repo_path(repo_root, contract["performance"]["root"])
    manifest_path = performance_root / contract["performance"]["manifest"]
    validation_path = performance_root / contract["performance"]["validation"]
    for required in (
        performance_root / "performance_metrics.csv",
        manifest_path,
        validation_path,
    ):
        if not required.is_file():
            raise ValueError(f"required final performance file is missing: {required}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("sources", [])
    keys = [(int(item["obs"]), str(item["method"])) for item in records]
    if len(records) != 24 or len(set(keys)) != 24 or set(keys) != expected_performance_keys:
        raise ValueError(
            "final performance manifest must contain exactly 24 unique "
            "obs-method sources"
        )

    performance_sources: dict[int, dict[str, list[Path]]] = {
        obs: {} for obs in obstacles
    }
    identity_records = 0
    forbidden_roots = [
        _repo_path(repo_root, item).resolve()
        for item in contract.get("forbidden_roots", [])
    ]
    for record in records:
        obs = int(record["obs"])
        method = str(record["method"])
        prefixes = record.get("prefixes", [])
        if len(prefixes) != 1:
            raise ValueError(f"obs{obs} {method} must have one canonical prefix")
        prefix = _repo_path(repo_root, prefixes[0]).resolve()
        if method in ("cbf_vo", "corecbf"):
            try:
                prefix.relative_to(performance_root.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"obs{obs} {method} is outside the final performance root"
                ) from exc
            if any(prefix == root or root in prefix.parents for root in forbidden_roots):
                raise ValueError(f"obs{obs} {method} uses a forbidden legacy root")
            hashes = record.get("resolved_config_sha256", [])
            if len(hashes) != 1:
                raise ValueError(f"obs{obs} {method} requires one resolved hash")
            _validate_controller_identity(
                Path(f"{prefix}_resolved_config.json"),
                str(hashes[0]),
                contract["identities"][method],
                f"performance obs{obs} {method}",
            )
            identity_records += 1
        report_method = FIGURE1_METHOD_KEYS[method]
        performance_sources[obs][report_method] = [prefix]

    latency_root = _repo_path(repo_root, contract["latency"]["root"])
    latency_manifest_path = latency_root / contract["latency"]["manifest"]
    required_latency = (
        latency_manifest_path,
        latency_root / contract["latency"]["metrics"],
        latency_root / contract["latency"]["validation"],
        latency_root / contract["latency"]["gate"],
    )
    for required in required_latency:
        if not required.is_file():
            raise ValueError(f"required final latency file is missing: {required}")
    latency_manifest = json.loads(
        latency_manifest_path.read_text(encoding="utf-8")
    )
    latency_records = latency_manifest.get("formal_sources", [])
    expected_latency_keys = {
        (obs, method)
        for obs in obstacles
        for method in contract["methods"]
    }
    latency_keys = [
        (int(item["obs"]), str(item["method"])) for item in latency_records
    ]
    if (
        len(latency_records) != 24
        or len(set(latency_keys)) != 24
        or set(latency_keys) != expected_latency_keys
    ):
        raise ValueError(
            "final latency manifest must contain exactly 24 unique formal sources"
        )
    if latency_manifest.get("canonical_latency_bundle") != contract["latency"]["root"]:
        raise ValueError("latency manifest names the wrong canonical bundle")
    for record in latency_records:
        obs = int(record["obs"])
        method = str(record["method"])
        if method == "cwvl":
            continue
        prefix = latency_root / str(record["prefix"])
        _validate_controller_identity(
            Path(f"{prefix}_resolved_config.json"),
            str(record.get("resolved_sha256", "")),
            contract["identities"][method],
            f"latency obs{obs} {method}",
        )
        identity_records += 1

    return {
        "performance_sources": performance_sources,
        "identity_records": identity_records,
        "performance_root": performance_root.resolve(),
        "latency_root": latency_root.resolve(),
    }


def load_canonical_figure1_report(repo_root: Path) -> dict[str, Any]:
    repo_root = Path(repo_root).resolve()
    contract = load_final_cbf_source_contract(repo_root)
    validated_sources = validate_final_cbf_sources(repo_root, contract)
    canonical_root = validated_sources["performance_root"]
    performance_path = canonical_root / "performance_metrics.csv"
    manifest_path = canonical_root / "source_manifest.json"
    validation_path = canonical_root / "validation_report.json"
    latency_root = validated_sources["latency_root"]
    latency_metrics_path = latency_root / "latency_metrics.csv"
    latency_validation_path = latency_root / "validation_report.json"
    latency_gate_path = latency_root / "gate_report.json"

    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("status") != "pass":
        raise ValueError("canonical validation status is not pass")
    if int(validation.get("episodes_per_method_per_density", 0)) != 200:
        raise ValueError("canonical Figure 1 requires 200 episodes per method")
    if validation.get("map_seed_pairing_verified") is not True:
        raise ValueError("canonical map-seed pairing is not verified")

    latency_validation = json.loads(
        latency_validation_path.read_text(encoding="utf-8")
    )
    if latency_validation.get("valid") is not True:
        raise ValueError("controlled latency validation did not pass")
    if int(latency_validation.get("episodes_per_arm", 0)) != 20:
        raise ValueError("controlled latency source requires 20 episodes per arm")
    if latency_validation.get("map_seed_pairing_verified") is not True:
        raise ValueError("controlled latency map-seed pairing is not verified")
    latency_gate = json.loads(latency_gate_path.read_text(encoding="utf-8"))
    if latency_gate.get("passed") is not True:
        raise ValueError("controlled latency stability gate did not pass")

    selected = set(FIGURE1_OBSTACLE_COUNTS)
    metric_rows = [
        row
        for row in _read_csv(performance_path)
        if int(row["obs"]) in selected
    ]
    expected_pairs = {
        (obs, method)
        for obs in FIGURE1_OBSTACLE_COUNTS
        for method in FIGURE1_METHOD_KEYS
    }
    metric_by_key = {
        (int(row["obs"]), row["method"]): row for row in metric_rows
    }
    if (
        set(metric_by_key) != expected_pairs
        or len(metric_rows) != len(expected_pairs)
    ):
        raise ValueError("canonical performance table is incomplete or duplicated")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_by_key = {
        (int(entry["obs"]), str(entry["method"])): entry
        for entry in manifest["sources"]
        if int(entry["obs"]) in selected
    }
    if set(source_by_key) != expected_pairs:
        raise ValueError("canonical source manifest is incomplete")

    latency_rows = [
        row
        for row in _read_csv(latency_metrics_path)
        if row["scope"] == "density"
        and int(row["obstacles"]) in selected
    ]
    expected_latency_pairs = {
        (obs, method)
        for obs in FIGURE1_OBSTACLE_COUNTS
        for method in FIGURE1_METHOD_KEYS
    }
    latency_by_key = {
        (int(row["obstacles"]), row["method"]): row
        for row in latency_rows
    }
    if (
        set(latency_by_key) != expected_latency_pairs
        or len(latency_rows) != len(expected_latency_pairs)
    ):
        raise ValueError("controlled latency table is incomplete or duplicated")

    counts: dict[str, dict[str, Any]] = {}
    episode_rows: dict[str, dict[str, list[dict[str, str]]]] = {}
    source_paths: dict[str, dict[str, str]] = {}
    for obs in FIGURE1_OBSTACLE_COUNTS:
        count_key = str(obs)
        counts[count_key] = {}
        episode_rows[count_key] = {}
        source_paths[count_key] = {}
        reference_keys: list[tuple[str, int]] | None = None
        for canonical_method, report_method in FIGURE1_METHOD_KEYS.items():
            metric = metric_by_key[(obs, canonical_method)]
            if int(metric["episodes"]) != 200:
                raise ValueError(
                    f"obs{obs} {canonical_method} does not contain 200 episodes"
                )
            success_count = int(metric["strict_success_count"])
            rate = float(metric["strict_success_rate_pct"]) / 100.0
            latency_metric = latency_by_key[(obs, canonical_method)]
            if int(latency_metric["episodes"]) != 20:
                raise ValueError(
                    f"obs{obs} {canonical_method} latency arm is not 20 episodes"
                )
            latency = float(latency_metric["control_total_ms_mean"])
            timed_steps = int(latency_metric["steps"])
            if (
                not np.isfinite(rate)
                or not 0.0 <= rate <= 1.0
                or not np.isfinite(latency)
                or latency < 0.0
                or timed_steps <= 0
            ):
                raise ValueError(
                    f"obs{obs} {canonical_method} has invalid metrics"
                )

            prefixes = source_by_key[(obs, canonical_method)]["prefixes"]
            if len(prefixes) != 1:
                raise ValueError(
                    "canonical Figure 1 requires one materialized source prefix"
                )
            prefix = _repo_path(repo_root, prefixes[0])
            rows = _read_csv(Path(f"{prefix}_episodes.csv"))
            if len(rows) != 200:
                raise ValueError(
                    f"obs{obs} {canonical_method} episode count is not 200"
                )
            keys = [_episode_key(row) for row in rows]
            if len(set(keys)) != 200:
                raise ValueError(
                    f"obs{obs} {canonical_method} episode keys are duplicated"
                )
            if reference_keys is None:
                reference_keys = keys
            elif keys != reference_keys:
                raise ValueError(f"obs{obs} canonical episode keys do not align")
            if sum(int(row["strict_success"]) for row in rows) != success_count:
                raise ValueError(
                    f"obs{obs} {canonical_method} success count does not match"
                )

            counts[count_key][report_method] = {
                "strict_success_count": success_count,
                "strict_success_rate": rate,
                "latency": {
                    "control_total_ms": {
                        "mean": latency,
                        "count": timed_steps,
                    }
                },
            }
            episode_rows[count_key][report_method] = rows
            source_paths[count_key][report_method] = str(prefix)

    return {
        "protocol": {
            "counts": list(FIGURE1_OBSTACLE_COUNTS),
            "episode_rows": episode_rows,
            "provenance": {
                "canonical_root": str(canonical_root.resolve()),
                "performance_metrics": str(performance_path.resolve()),
                "source_manifest": str(manifest_path.resolve()),
                "validation_report": str(validation_path.resolve()),
                "validation_status": "pass",
                "episode_sources": source_paths,
                "latency_root": str(latency_root.resolve()),
                "latency_metrics": str(latency_metrics_path.resolve()),
                "latency_validation_report": str(
                    latency_validation_path.resolve()
                ),
                "latency_gate_report": str(latency_gate_path.resolve()),
                "latency_validation_status": "pass",
                "latency_episodes_per_method_per_density": 20,
                "latency_process_priority": latency_validation.get(
                    "process_priority"
                ),
                "latency_processor_affinity": latency_validation.get(
                    "processor_affinity_logical_processors"
                )
                or latency_gate.get("processor_affinity_logical_processors"),
            },
        },
        "counts": counts,
    }


def _load_unique_episode(
    prefixes: list[Path], key: tuple[str, int]
) -> dict[str, str]:
    matches = [
        row
        for prefix in prefixes
        for row in _read_csv(Path(f"{prefix}_episodes.csv"))
        if _episode_key(row) == key
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one episode for {key}, found {len(matches)}"
        )
    return matches[0]


def _load_unique_offline_colregs(
    paths: list[Path], key: tuple[str, int]
) -> dict[str, str]:
    matches = [
        row
        for path in paths
        for row in _read_csv(path)
        if _episode_key(row) == key
    ]
    if len(matches) != 1:
        raise ValueError(
            f"offline COLREGs row missing or duplicated for {key}"
        )
    return matches[0]


def merge_episode_batches(
    paths: list[Path], *, expected_count: int = 200
) -> list[dict[str, str]]:
    rows = [row for path in paths for row in _read_csv(Path(path))]
    keys = [_episode_key(row) for row in rows]
    if len(rows) != expected_count or len(set(keys)) != expected_count:
        raise ValueError(
            f"formal episode batches must contain {expected_count} unique keys"
        )
    return sorted(rows, key=_episode_key)


def merge_result_summaries(
    summaries: list[dict[str, Any]],
) -> dict[str, float | int]:
    episodes = sum(int(summary["episodes"]) for summary in summaries)
    successes = sum(
        int(summary["strict_success_count"]) for summary in summaries
    )
    latency_count = sum(
        int(summary["step_latency_count"]) for summary in summaries
    )
    if episodes <= 0 or latency_count <= 0:
        raise ValueError("formal summaries require positive sample counts")
    latency_total = sum(
        float(summary["control_total_ms_mean"])
        * int(summary["step_latency_count"])
        for summary in summaries
    )
    return {
        "episodes": episodes,
        "strict_success_count": successes,
        "strict_success_rate": successes / episodes,
        "step_latency_count": latency_count,
        "control_total_ms_mean": latency_total / latency_count,
    }


def load_figure1_report(
    sources: dict[int, dict[str, list[Path]]],
) -> dict[str, Any]:
    counts: dict[str, dict[str, Any]] = {}
    episode_rows: dict[str, dict[str, list[dict[str, str]]]] = {}
    for obstacle_count in sorted(sources):
        count_key = str(obstacle_count)
        counts[count_key] = {}
        episode_rows[count_key] = {}
        reference_keys: list[tuple[str, int]] | None = None
        for method in ("cwvl", "cbf_vo", "full_corecbf"):
            prefixes = [Path(prefix) for prefix in sources[obstacle_count][method]]
            rows = merge_episode_batches([
                Path(f"{prefix}_episodes.csv") for prefix in prefixes
            ])
            summaries = [json.loads(
                Path(f"{prefix}_summary.json").read_text(encoding="utf-8")
            ) for prefix in prefixes]
            merged = merge_result_summaries(summaries)
            keys = [_episode_key(row) for row in rows]
            if reference_keys is None:
                reference_keys = keys
            elif keys != reference_keys:
                raise ValueError(
                    f"obs{obstacle_count} episode keys must align across methods"
                )
            row_successes = sum(int(row["strict_success"]) for row in rows)
            if (
                int(merged["episodes"]) != len(rows)
                or int(merged["strict_success_count"]) != row_successes
            ):
                raise ValueError(
                    f"obs{obstacle_count} {method} summary does not match episode rows"
                )
            episode_rows[count_key][method] = rows
            counts[count_key][method] = {
                "strict_success_count": merged["strict_success_count"],
                "strict_success_rate": merged["strict_success_rate"],
                "latency": {
                    "control_total_ms": {
                        "mean": merged["control_total_ms_mean"],
                        "count": merged["step_latency_count"],
                    }
                },
            }
    return {
        "protocol": {
            "counts": sorted(sources),
            "episode_rows": episode_rows,
        },
        "counts": counts,
    }


def current_figure1_sources(
    repo_root: Path,
) -> dict[int, dict[str, list[Path]]]:
    repo_root = Path(repo_root)
    contract = load_final_cbf_source_contract(repo_root)
    return validate_final_cbf_sources(
        repo_root, contract
    )["performance_sources"]


def current_case_sources(
    repo_root: Path, obstacle_count: int
) -> dict[str, list[Path]]:
    sources = current_figure1_sources(Path(repo_root))
    if obstacle_count not in sources:
        raise ValueError(
            f"unsupported current case obstacle count: {obstacle_count}"
        )
    return sources[obstacle_count]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("source rows must not be empty")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_paper_report(report_path: Path) -> dict[str, Any]:
    return json.loads(Path(report_path).read_text(encoding="utf-8"))


def _paired_outcome_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    comparators = (("cbf_vo", "CBF-VO"),)
    for count in report["protocol"]["counts"]:
        rows_by_method = report["protocol"].get("episode_rows", {}).get(
            str(count)
        )
        prefixes = report["protocol"].get("source_prefixes", {}).get(
            str(count)
        )
        core_rows = (
            rows_by_method["full_corecbf"]
            if rows_by_method is not None
            else _read_csv(Path(f"{prefixes['full_corecbf']}_episodes.csv"))
        )
        for key, label in comparators:
            counts = paired_success_counts(
                (
                    rows_by_method[key]
                    if rows_by_method is not None
                    else _read_csv(Path(f"{prefixes[key]}_episodes.csv"))
                ),
                core_rows,
            )
            rows.append({
                "obstacles": int(count),
                "comparator": label,
                **counts,
            })
    return rows


def _panel_label(
    ax, label: str, *, x: float = 0.5, y: float = -0.28
) -> None:
    ax.text(
        x,
        y,
        f"({label})",
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="center",
        va="top",
        clip_on=False,
    )


def _export(fig, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{stem}.{suffix}" for suffix in ("svg", "pdf", "tiff", "png")]
    for path in paths:
        kwargs = {"dpi": 600} if path.suffix == ".tiff" else {}
        if path.suffix == ".png":
            kwargs["dpi"] = 300
        fig.savefig(path, facecolor="white", **kwargs)
    plt.close(fig)
    return paths


def _result_series(report: dict[str, Any]) -> list[dict[str, float | int]]:
    rows = []
    for count in report["protocol"]["counts"]:
        methods = report["counts"][str(count)]
        rows.append({
            "obstacles": int(count),
            "cwvl_success": float(methods["cwvl"]["strict_success_rate"]),
            "cbf_success": float(methods["cbf_vo"]["strict_success_rate"]),
            "core_success": float(
                methods["full_corecbf"]["strict_success_rate"]
            ),
            "cwvl_mean_ms": float(
                methods["cwvl"]["latency"]["control_total_ms"]["mean"]
            ),
            "cbf_mean_ms": float(
                methods["cbf_vo"]["latency"]["control_total_ms"]["mean"]
            ),
            "core_mean_ms": float(
                methods["full_corecbf"]["latency"]["control_total_ms"]["mean"]
            ),
        })
    return rows


def _plot_results(
    result_rows: list[dict[str, float | int]],
    paired_rows: list[dict[str, Any]],
):
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 72 / 25.4))
    ax_a, ax_b, ax_c = axes

    counts = [int(row["obstacles"]) for row in result_rows]
    ax_a.plot(
        counts,
        [float(row["cwvl_success"]) * 100 for row in result_rows],
        color=CWVL_COLOR,
        marker="D",
        ms=3.7,
        lw=1.4,
    )
    ax_a.plot(
        counts,
        [float(row["cbf_success"]) * 100 for row in result_rows],
        color=CBF_COLOR,
        marker="o",
        ms=4,
        lw=1.5,
    )
    ax_a.plot(
        counts,
        [float(row["core_success"]) * 100 for row in result_rows],
        color=CORE_COLOR,
        marker="s",
        ms=4,
        lw=1.5,
    )
    endpoint_labels = []
    for value, color in (
        (float(result_rows[-1]["cwvl_success"]) * 100, CWVL_COLOR),
        (float(result_rows[-1]["cbf_success"]) * 100, CBF_COLOR),
        (float(result_rows[-1]["core_success"]) * 100, CORE_COLOR),
    ):
        label = ax_a.annotate(
            f"{value:.1f}%",
            xy=(counts[-1], value),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=4.8,
            color=color,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "pad": 0.15,
                "alpha": 0.85,
            },
        )
        endpoint_labels.append(label)
    ax_a.set_ylim(0, 105)
    ax_a.set_xlim(min(counts) - 0.3, max(counts) + 0.85)
    ax_a.set_xticks(counts)
    ax_a.set_xlabel("Number of target ships")
    ax_a.set_ylabel("Success (%)")
    _panel_label(ax_a, "a")

    comparator_order = {"CBF-VO": 0}
    paired_rows = sorted(
        paired_rows,
        key=lambda row: (
            int(row["obstacles"]), comparator_order[str(row["comparator"])],
        ),
    )
    categories = (
        ("both_success", "Both succeed", "#B8C7D9"),
        ("core_only_success", "CoRe only", CORE_COLOR),
        ("comparator_only_success", "CBF-VO only", CBF_COLOR),
        ("both_failure", "Both fail", "#D8D8D8"),
    )
    y_positions = np.arange(len(paired_rows), dtype=float)
    left = np.zeros(len(paired_rows), dtype=float)
    for key, label, color in categories:
        values = np.asarray([float(row[key]) for row in paired_rows])
        ax_b.barh(
            y_positions,
            values,
            left=left,
            height=0.68,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            label=label,
        )
        for y, x0, value in zip(y_positions, left, values):
            if value >= 12:
                ax_b.text(
                    x0 + value / 2,
                    y,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=4.8,
                    color="#333333",
                )
        left += values
    episodes = {int(row["episodes"]) for row in paired_rows}
    if len(episodes) != 1:
        raise ValueError("paired rows must use a common episode count")
    episode_count = episodes.pop()
    count_column_x = episode_count * 1.02
    for y, row in zip(y_positions, paired_rows):
        ax_b.text(
            count_column_x,
            y,
            f"{int(row['core_only_success'])} / "
            f"{int(row['comparator_only_success'])}",
            ha="left",
            va="center",
            fontsize=4.9,
            color="#333333",
        )
    ax_b.set_xlim(0, episode_count * 1.16)
    ax_b.set_yticks(
        y_positions,
        [str(int(row["obstacles"])) for row in paired_rows],
        fontsize=5.3,
    )
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Number of scenarios", fontsize=6.5)
    ax_b.set_ylabel("Number of target ships")
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=5.1,
        handlelength=1.2,
        columnspacing=0.8,
    )
    _panel_label(ax_b, "b")

    latency_counts = [int(row["obstacles"]) for row in result_rows]
    cbf_latency = [float(row["cbf_mean_ms"]) for row in result_rows]
    core_latency = [float(row["core_mean_ms"]) for row in result_rows]
    latency_x = np.arange(len(latency_counts), dtype=float)
    latency_width = 0.34
    ax_c.bar(
        latency_x - latency_width / 2,
        cbf_latency,
        width=latency_width,
        color=CBF_COLOR,
        edgecolor="white",
        linewidth=0.4,
    )
    ax_c.bar(
        latency_x + latency_width / 2,
        core_latency,
        width=latency_width,
        color=CORE_COLOR,
        edgecolor="white",
        linewidth=0.4,
    )
    latency_max = max(cbf_latency + core_latency)
    latency_ylim = max(
        1.0,
        float(np.ceil((latency_max + 0.7) * 2.0) / 2.0),
    )
    value_offset = 0.015 * latency_ylim
    cbf_label_y = np.asarray(cbf_latency) + value_offset
    core_label_y = np.asarray(core_latency) + value_offset
    close_label_threshold = 0.04 * latency_ylim
    close_label_stagger = 0.035 * latency_ylim
    for index, (cbf_value, core_value) in enumerate(zip(
        cbf_latency, core_latency
    )):
        if abs(cbf_value - core_value) < close_label_threshold:
            if cbf_value >= core_value:
                cbf_label_y[index] += close_label_stagger
            else:
                core_label_y[index] += close_label_stagger
    for x, value, label_y in zip(
        latency_x - latency_width / 2, cbf_latency, cbf_label_y
    ):
        ax_c.text(
            x,
            label_y,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=4.1,
            color=CBF_COLOR,
        )
    for x, value, label_y in zip(
        latency_x + latency_width / 2, core_latency, core_label_y
    ):
        ax_c.text(
            x,
            label_y,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=4.1,
            color=CORE_COLOR,
        )
    ax_c.set_ylim(0.0, latency_ylim)
    ax_c.set_xticks(latency_x, latency_counts)
    ax_c.set_xlabel("Number of target ships", fontsize=6.5)
    ax_c.set_ylabel("Mean online control time (ms/step)")
    _panel_label(ax_c, "c")

    handles = [
        plt.Line2D(
            [], [], color=CWVL_COLOR, marker="D", lw=1.4, label="CWVL"
        ),
        plt.Line2D([], [], color=CBF_COLOR, marker="o", lw=1.5, label="CBF-VO"),
        plt.Line2D(
            [], [], color=CORE_COLOR, marker="s", lw=1.5,
            label="Proposed CoReCBF-QP"
        ),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.25,
        top=0.82,
        wspace=0.62,
    )
    panel_c_position = ax_c.get_position()
    panel_c_extra_width = 0.05
    ax_c.set_position([
        panel_c_position.x0 - panel_c_extra_width,
        panel_c_position.y0,
        panel_c_position.width + panel_c_extra_width,
        panel_c_position.height,
    ])
    # Lay out the endpoint labels after the axes have their final dimensions.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = fig.dpi / 72
    previous_top = -np.inf
    for label in sorted(endpoint_labels, key=lambda item: item.xy[1]):
        bounds = label.get_window_extent(renderer)
        shift = max(0, previous_top + 3 * pixels_per_point - bounds.y0)
        label.set_position((5, shift / pixels_per_point))
        previous_top = bounds.y1 + shift
    return fig


def write_results_bundle(
    report_path: Path | dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    report = (
        report_path
        if isinstance(report_path, dict)
        else _load_paper_report(report_path)
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paired_rows = _paired_outcome_rows(report)
    paired_path = output_dir / f"{FIGURE1_STEM}_paired_effects.csv"
    _write_csv(paired_path, paired_rows)
    performance_rows = _result_series(report)
    performance_path = (
        output_dir / f"{FIGURE1_STEM}_performance_statistics.csv"
    )
    _write_csv(performance_path, performance_rows)
    figure_paths = _export(
        _plot_results(performance_rows, paired_rows),
        output_dir,
        FIGURE1_STEM,
    )
    source = dict(report.get("protocol", {}).get("provenance", {}))
    episode_counts = {int(row["episodes"]) for row in paired_rows}
    source.update({
        "obstacle_counts": list(report["protocol"]["counts"]),
        "success_methods": ["cwvl", "cbf_vo", "corecbf"],
        "latency_methods": ["cbf_vo", "corecbf"],
        "latency_metric": "control_total_ms",
        "latency_aggregation": "step_weighted_mean",
        "episodes_per_method_per_density": (
            episode_counts.pop() if len(episode_counts) == 1 else None
        ),
    })
    provenance_path = output_dir / f"{FIGURE1_STEM}_source_report.json"
    provenance_path.write_text(
        json.dumps(source, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "figures": figure_paths,
        "performance": performance_path,
        "paired": paired_path,
        "provenance": provenance_path,
    }


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _load_filtered_obstacle_trajectory(
    *,
    map_path: Path,
    resolved_config_path: Path,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    map_path = Path(map_path)
    resolved = json.loads(
        Path(resolved_config_path).read_text(encoding="utf-8")
    )
    env_kwargs = dict(resolved["env_kwargs"])
    if env_kwargs.get("kf_cache_mode") != "read_strict":
        raise ValueError("formal obstacle trajectories require read_strict KF cache")
    if "grid_map" in env_kwargs:
        env_kwargs["grid_map"] = np.asarray(env_kwargs["grid_map"], dtype=np.uint8)
    env_kwargs["scenario_dir"] = map_path.parent

    def resolve_cache(path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate).resolve()

    cache_dir = env_kwargs.get("kf_cache_dir")
    if isinstance(cache_dir, (list, tuple)):
        env_kwargs["kf_cache_dir"] = [resolve_cache(path) for path in cache_dir]
    elif cache_dir:
        env_kwargs["kf_cache_dir"] = resolve_cache(cache_dir)
    else:
        raise ValueError("resolved evaluation config has no KF cache directory")

    with np.load(map_path, allow_pickle=False) as data:
        truth_shape = np.asarray(data["dyn_traj"]).shape
    if len(truth_shape) != 3 or truth_shape[2] < 4:
        raise ValueError("scenario dynamic-obstacle trajectory has invalid shape")

    env = USVEnvMinimal(**env_kwargs)
    try:
        load_scenario_into_env(env, map_path)
        env.reset(seed=int(seed))
        if not bool(getattr(env, "_kf_cache_hit", False)):
            raise RuntimeError("formal KF replay cache did not produce a strict hit")
        if not hasattr(env, "_kf_reference_hat"):
            raise RuntimeError("formal environment did not expose the KF reference history")
        reference = np.asarray(env._kf_reference_hat, dtype=float)
        expected_shape = (truth_shape[1], truth_shape[0], 4)
        if reference.shape != expected_shape:
            raise ValueError(
                "KF replay estimate shape does not match the scenario: "
                f"expected {expected_shape}, got {reference.shape}"
            )
        if not np.all(np.isfinite(reference)):
            raise ValueError("KF replay estimates must be finite")
        filtered = np.transpose(reference, (1, 0, 2)).copy()
        with np.load(env._kf_cache_path, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata_json"]))
        mismatch_start = int(metadata["burst_start_step"])
        mismatch_end = mismatch_start + int(metadata["burst_duration_steps"])
        provenance = {
            "obstacle_trajectory_source": "kf_replay_cache",
            "kf_cache_hit": True,
            "kf_cache_path": str(env._kf_cache_path),
            "filtered_obstacle_shape": list(filtered.shape),
            "mismatch_start_step": mismatch_start,
            "mismatch_end_step": mismatch_end,
        }
        return filtered, provenance
    finally:
        env.close()


def _path_xy(
    steps: list[dict[str, Any]], init_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([float(init_pos[0]), *[float(row["ship_x"]) for row in steps]])
    y = np.asarray([float(init_pos[1]), *[float(row["ship_y"]) for row in steps]])
    return x, y


def _figure2_temporal_cutoffs(
    steps: list[dict[str, Any]],
    goal: np.ndarray,
    *,
    dt: float,
    arrival_radius_m: float = 1.0,
    strict: bool = True,
) -> list[dict[str, Any]]:
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if arrival_radius_m <= 0.0:
        raise ValueError("arrival radius must be positive")
    if not steps:
        raise ValueError("CoReCBF-QP steps must not be empty")
    goal_xy = np.asarray(goal, dtype=float).reshape(-1)
    if goal_xy.size < 2 or not np.all(np.isfinite(goal_xy[:2])):
        raise ValueError("goal must contain two finite coordinates")

    ordered = sorted(steps, key=lambda row: int(row["step"]))
    step_lookup = {int(row["step"]): index for index, row in enumerate(ordered)}
    requested = []
    for time_s in (7.0, 17.0):
        step = int(round(time_s / dt))
        if step not in step_lookup:
            if strict:
                raise ValueError(
                    f"CoReCBF-QP record has no state at {time_s:g} s"
                )
            step = int(ordered[-1]["step"])
            time_s = float(step * dt)
        requested.append((step, time_s, f"CoReCBF-QP (t = {time_s:g} s)"))

    arrival = next(
        (
            row
            for row in ordered
            if np.hypot(
                float(row["ship_x"]) - goal_xy[0],
                float(row["ship_y"]) - goal_xy[1],
            )
            <= arrival_radius_m
        ),
        None,
    )
    if arrival is None:
        if strict:
            raise ValueError(
                "CoReCBF-QP record never enters the "
                f"{arrival_radius_m:g} m goal radius"
            )
        arrival = ordered[-1]
    arrival_step = int(arrival["step"])
    arrival_time_s = float(arrival_step * dt)
    requested.append((
        arrival_step,
        arrival_time_s,
        f"Arrival (t = {arrival_time_s:g} s)",
    ))

    return [
        {
            "step": step,
            "time_s": time_s,
            "title": title,
            "steps": ordered[:step_lookup[step] + 1],
        }
        for step, time_s, title in requested
    ]


def _time_marker_indices(
    step_numbers: np.ndarray,
    *,
    dt: float,
    interval_s: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    steps = np.asarray(step_numbers, dtype=float)
    if steps.ndim != 1 or steps.size == 0:
        raise ValueError("step numbers must be a non-empty one-dimensional array")
    if dt <= 0.0 or interval_s <= 0.0:
        raise ValueError("dt and marker interval must be positive")
    times = steps * dt
    targets = np.arange(0.0, times[-1] + 1e-9, interval_s)
    indices = []
    labels = []
    for target in targets:
        index = int(np.argmin(np.abs(times - target)))
        if abs(times[index] - target) <= 0.51 * dt:
            indices.append(index)
            labels.append(int(round(target)))
    return np.asarray(indices, dtype=int), np.asarray(labels, dtype=int)


def _boundary_stopped_marker_indices(
    track: np.ndarray,
    marker_indices: np.ndarray,
    *,
    limits: tuple[float, float, float, float],
    boat_length: float,
) -> np.ndarray:
    indices = np.asarray(marker_indices, dtype=int)
    if indices.size < 2:
        return indices.copy()
    half_length = 0.5 * float(boat_length)
    xmin, xmax, ymin, ymax = (float(value) for value in limits)
    selected = [int(indices[0])]
    for current_index in indices[1:]:
        previous_index = selected[-1]
        previous = np.asarray(track[previous_index, :2], dtype=float)
        current = np.asarray(track[int(current_index), :2], dtype=float)
        at_boundary = (
            previous[0] - xmin <= half_length
            or xmax - previous[0] <= half_length
            or previous[1] - ymin <= half_length
            or ymax - previous[1] <= half_length
        )
        if at_boundary and np.linalg.norm(current - previous) < half_length:
            break
        selected.append(int(current_index))
    return np.asarray(selected, dtype=int)


def _track_headings(track: np.ndarray) -> np.ndarray:
    if track.shape[1] >= 4:
        velocity = track[:, 2:4]
    else:
        velocity = np.zeros((len(track), 2), dtype=float)
    displacement = np.column_stack((
        np.gradient(track[:, 0]),
        np.gradient(track[:, 1]),
    ))
    moving = np.linalg.norm(velocity, axis=1) > 1e-9
    direction = np.where(moving[:, None], velocity, displacement)
    return np.arctan2(direction[:, 1], direction[:, 0])


def _marker_headings(track: np.ndarray, marker_indices: np.ndarray) -> np.ndarray:
    positions = np.asarray(track, dtype=float)[marker_indices, :2]
    if len(positions) == 1:
        return _track_headings(track)[marker_indices]
    displacement = np.diff(positions, axis=0)
    moving = np.linalg.norm(displacement, axis=1) >= 0.5
    if not np.any(moving):
        return _track_headings(track)[marker_indices]
    first = displacement[int(np.flatnonzero(moving)[0])]
    headings = np.empty(len(positions), dtype=float)
    headings[0] = np.arctan2(first[1], first[0])
    for index, delta in enumerate(displacement, start=1):
        headings[index] = (
            np.arctan2(delta[1], delta[0]) if moving[index - 1] else headings[index - 1]
        )
    return headings


def _add_boat_model(
    ax,
    *,
    x: float,
    y: float,
    heading: float,
    color: str,
    time_label: str | int | None,
    length: float,
) -> None:
    hull = length * np.asarray([
        [0.55, 0.00],
        [0.22, 0.24],
        [-0.38, 0.20],
        [-0.48, 0.00],
        [-0.38, -0.20],
        [0.22, -0.24],
    ])
    cosine, sine = np.cos(heading), np.sin(heading)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    vertices = hull @ rotation.T + np.asarray([x, y])
    ax.add_patch(Polygon(
        vertices,
        closed=True,
        facecolor=color,
        edgecolor="#202020",
        linewidth=0.4,
        zorder=5,
    ))
    if time_label is not None:
        ax.text(
            x,
            y,
            str(time_label),
            color="white",
            fontsize=BOAT_LABEL_FONT_SIZE,
            ha="center",
            va="center",
            zorder=6,
            clip_on=True,
        )


def _case_source_rows(
    method: str, steps: list[dict[str, Any]], dt: float
) -> list[dict[str, Any]]:
    return [
        {
            "method": method,
            "step": int(row["step"]),
            "time_s": dt * int(row["step"]),
            "ship_x": float(row["ship_x"]),
            "ship_y": float(row["ship_y"]),
            "ship_psi": float(row.get("ship_psi", float("nan"))),
            "ship_u": float(row["ship_u"]),
            "ship_v": float(row.get("ship_v", 0.0)),
            "action_yaw": float(row["action_yaw"]),
            "tau_r_cmd": float(row.get("tau_r_cmd", float("nan"))),
            "min_actual_distance": float(row["min_actual_distance"]),
            "intervened": int(_truthy(row.get("civo_shield_changed", False))),
            "fallback": int(_truthy(row.get("vo_cbf_fallback", False))),
        }
        for row in steps
    ]


def _plot_case_trajectory(
    ax,
    *,
    grid: np.ndarray,
    obstacle_traj: np.ndarray,
    init_pos: np.ndarray,
    goal: np.ndarray,
    steps: list[dict[str, Any]],
    limits: tuple[float, float, float, float],
    obstacle_horizon_steps: int,
    dt: float,
    color: str,
    title: str,
    collision: bool,
    cutoff_time_s: float | None = None,
) -> None:
    cmap = plt.colormaps["Greys"].copy()
    cmap.set_bad(alpha=0.0)
    occupied = np.ma.masked_where(grid <= 0, grid)
    ax.imshow(
        occupied,
        origin="lower",
        extent=(0, grid.shape[1], 0, grid.shape[0]),
        cmap=cmap,
        vmin=0,
        vmax=max(1.0, float(np.max(grid))),
        alpha=0.5,
    )
    horizon = min(obstacle_traj.shape[0], obstacle_horizon_steps + 1)
    boat_length = BOAT_LENGTH_FRACTION * min(
        limits[1] - limits[0], limits[3] - limits[2]
    )
    obstacle_indices, obstacle_labels = _time_marker_indices(
        np.arange(horizon), dt=dt
    )
    for obstacle in range(obstacle_traj.shape[1]):
        track = obstacle_traj[:horizon, obstacle]
        obstacle_color = OBSTACLE_COLORS[obstacle % len(OBSTACLE_COLORS)]
        ax.plot(
            track[:, 0],
            track[:, 1],
            color=obstacle_color,
            lw=0.65,
            alpha=0.72,
        )
        marker_indices = _boundary_stopped_marker_indices(
            track,
            obstacle_indices,
            limits=limits,
            boat_length=boat_length,
        )
        marker_labels = obstacle_labels[:len(marker_indices)]
        headings = _marker_headings(track, marker_indices)
        for index, label, heading in zip(
            marker_indices, marker_labels, headings
        ):
            _add_boat_model(
                ax,
                x=float(track[index, 0]),
                y=float(track[index, 1]),
                heading=float(heading),
                color=obstacle_color,
                time_label=int(label),
                length=boat_length,
            )
    x, y = _path_xy(steps, init_pos)
    ax.plot(x, y, color=color, lw=1.7)
    own_steps = np.asarray([0, *[int(row["step"]) for row in steps]])
    own_indices, own_labels = _time_marker_indices(own_steps, dt=dt)
    recorded_headings = np.asarray([
        float(row.get("ship_psi", float("nan"))) for row in steps
    ])
    fallback_headings = _track_headings(np.column_stack((x, y)))
    own_headings = np.asarray([
        recorded_headings[0] if recorded_headings.size else fallback_headings[0],
        *recorded_headings,
    ])
    own_headings = np.where(np.isfinite(own_headings), own_headings, fallback_headings)
    for index, label in zip(own_indices, own_labels):
        _add_boat_model(
            ax,
            x=float(x[index]),
            y=float(y[index]),
            heading=float(own_headings[index]),
            color=OWNSHIP_COLOR,
            time_label=int(label),
            length=boat_length,
        )
    ax.plot(goal[0], goal[1], marker="*", ms=7, color="#D69E2E", zorder=5)
    if collision:
        ax.plot(x[-1], y[-1], marker="X", ms=6, color="#B42318", zorder=6)
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=7, fontweight="bold", pad=3)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")


def _plot_case(
    *,
    grid: np.ndarray,
    obstacle_traj: np.ndarray,
    init_pos: np.ndarray,
    goal: np.ndarray,
    cwvl_steps: list[dict[str, Any]],
    cbf_steps: list[dict[str, Any]],
    core_steps: list[dict[str, Any]],
    limits: tuple[float, float, float, float],
    dt: float,
    strict_temporal_cutoffs: bool = True,
):
    fig = plt.figure(figsize=(183 / 25.4, 195 / 25.4))
    outer = fig.add_gridspec(
        3,
        6,
        height_ratios=(0.95, 0.95, 0.82),
        left=0.065,
        right=0.985,
        bottom=0.095,
        top=0.90,
        wspace=0.30,
        hspace=0.58,
    )
    ax_a = fig.add_subplot(outer[0, 1:3])
    ax_b = fig.add_subplot(outer[0, 3:5])
    temporal_axes = tuple(
        fig.add_subplot(outer[1, start:start + 2])
        for start in (0, 2, 4)
    )
    ax_d = fig.add_subplot(outer[2, 0:3])
    controls = outer[2, 3:6].subgridspec(2, 1, hspace=0.12)
    ax_speed = fig.add_subplot(controls[0, 0])
    ax_yaw = fig.add_subplot(controls[1, 0], sharex=ax_speed)
    obstacle_horizon_steps = max(len(cwvl_steps), len(cbf_steps), len(core_steps))

    trajectory_panels = (
        (ax_a, cwvl_steps, CWVL_COLOR, "CWVL: collision", True, "a"),
        (ax_b, cbf_steps, CBF_COLOR, "CWVL+CBF-VO: collision", True, "b"),
    )
    for ax, steps, color, title, collision, panel in trajectory_panels:
        _plot_case_trajectory(
            ax,
            grid=grid,
            obstacle_traj=obstacle_traj,
            init_pos=init_pos,
            goal=goal,
            steps=steps,
            limits=limits,
            obstacle_horizon_steps=obstacle_horizon_steps,
            dt=dt,
            color=color,
            title=title,
            collision=collision,
        )
        _panel_label(ax, panel)

    cutoffs = _figure2_temporal_cutoffs(
        core_steps, goal, dt=dt, strict=strict_temporal_cutoffs
    )
    for ax, cutoff, panel in zip(temporal_axes, cutoffs, ("c", "d", "e")):
        _plot_case_trajectory(
            ax,
            grid=grid,
            obstacle_traj=obstacle_traj,
            init_pos=init_pos,
            goal=goal,
            steps=cutoff["steps"],
            limits=limits,
            obstacle_horizon_steps=int(cutoff["step"]),
            dt=dt,
            color=CORE_COLOR,
            title=(
                "CoReCBF-QP: success"
                if panel == "e"
                else str(cutoff["title"])
            ),
            collision=False,
            cutoff_time_s=float(cutoff["time_s"]),
        )
        _panel_label(ax, panel)

    for steps, color, label in (
        (cwvl_steps, CWVL_COLOR, "CWVL"),
        (cbf_steps, CBF_COLOR, "CWVL+CBF-VO"),
        (core_steps, CORE_COLOR, "CWVL+CoReCBF-QP"),
    ):
        time = dt * np.asarray([int(row["step"]) for row in steps])
        clearance = np.asarray([float(row["min_actual_distance"]) for row in steps])
        ax_d.plot(
            time, clearance, color=color, lw=1.4, label="_nolegend_"
        )
        active = np.asarray([
            _truthy(row.get("civo_shield_changed", False)) for row in steps
        ])
        if label == "CWVL+CoReCBF-QP" and np.any(active):
            ax_d.scatter(
                time[active],
                clearance[active],
                s=8,
                facecolors="none",
                edgecolors=GAIN_COLOR,
                linewidths=0.7,
                zorder=4,
            )
    cbf_time = dt * np.asarray([int(row["step"]) for row in cbf_steps])
    cbf_clearance = np.asarray([
        float(row["min_actual_distance"]) for row in cbf_steps
    ])
    fallback = np.asarray([
        _truthy(row.get("vo_cbf_fallback", False)) for row in cbf_steps
    ])
    if np.any(fallback):
        ax_d.scatter(
            cbf_time[fallback],
            cbf_clearance[fallback],
            marker="x",
            s=18,
            color="#7B4C9A",
            linewidths=0.9,
            label="CBF-VO: no feasible correction",
            zorder=5,
        )
    ax_d.axhline(2.0, color="#B42318", lw=0.9, ls="--", label="2.0 m threshold")
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel("Minimum clearance (m)")
    ax_d.legend(fontsize=5.0, ncol=1, loc="upper left")
    _panel_label(ax_d, "f")

    for steps, color, label in (
        (cwvl_steps, CWVL_COLOR, "CWVL"),
        (cbf_steps, CBF_COLOR, "CWVL+CBF-VO"),
        (core_steps, CORE_COLOR, "CWVL+CoReCBF-QP"),
    ):
        time = dt * np.asarray([int(row["step"]) for row in steps])
        ax_speed.plot(
            time,
            [float(row["ship_u"]) for row in steps],
            color=color,
            lw=1.1,
            label=label,
        )
        ax_yaw.plot(
            time,
            [float(row["action_yaw"]) for row in steps],
            color=color,
            lw=1.1,
        )
    ax_speed.axhline(0.0, color=NEUTRAL_COLOR, lw=0.7, ls="--")
    ax_speed.set_ylabel("Surge speed\n(m s$^{-1}$)")
    ax_speed.tick_params(labelbottom=False)
    ax_yaw.axhline(0.0, color=NEUTRAL_COLOR, lw=0.7, ls="--")
    ax_yaw.set_ylabel("Yaw action")
    ax_yaw.set_xlabel("Time (s)")
    _panel_label(ax_yaw, "g", y=-0.58)

    handles = [
        plt.Line2D([], [], color=CWVL_COLOR, lw=1.5, label="CWVL"),
        plt.Line2D([], [], color=CBF_COLOR, lw=1.5, label="CWVL+CBF-VO"),
        plt.Line2D(
            [], [], color=CORE_COLOR, lw=1.5, label="CWVL+CoReCBF-QP"
        ),
        plt.Line2D(
            [], [], marker="o", ls="", ms=4, color=GAIN_COLOR, label="Intervention"
        ),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.985))
    vessel_handles = [
        Patch(
            facecolor=OWNSHIP_COLOR,
            edgecolor="#202020",
            linewidth=0.4,
            label="OS",
        ),
        *[
            Patch(
                facecolor=color,
                edgecolor="#202020",
                linewidth=0.4,
                label=f"TS{index}",
            )
            for index, color in enumerate(OBSTACLE_COLORS[:10], start=1)
        ],
    ]
    fig.legend(
        handles=vessel_handles,
        loc="center right",
        bbox_to_anchor=(0.995, 0.735),
        ncol=1,
        fontsize=7.0,
        handlelength=1.35,
        handleheight=1.35,
        labelspacing=0.4,
        borderaxespad=0.0,
    )
    return fig


def write_case_bundle_from_records(
    *,
    map_path: Path,
    obstacle_count: int,
    cwvl_episode: dict[str, Any],
    cbf_episode: dict[str, Any],
    core_episode: dict[str, Any],
    cwvl_steps: list[dict[str, Any]],
    cbf_steps: list[dict[str, Any]],
    core_steps: list[dict[str, Any]],
    filtered_obstacle_traj: np.ndarray,
    obstacle_provenance: dict[str, Any],
    selection: dict[str, Any],
    output_dir: Path,
    dt: float = 0.1,
    strict_temporal_cutoffs: bool = False,
) -> dict[str, Any]:
    with np.load(map_path, allow_pickle=False) as data:
        grid = np.asarray(data["grid"])
        init_pos = np.asarray(data["init_pos"], dtype=float)
        goal = np.asarray(data["goal"], dtype=float)
        true_obstacle_traj = np.asarray(data["dyn_traj"], dtype=float)
    filtered_obstacle_traj = np.asarray(filtered_obstacle_traj, dtype=float)
    expected_prefix = (int(filtered_obstacle_traj.shape[0]), int(obstacle_count))
    if (
        filtered_obstacle_traj.ndim != 3
        or filtered_obstacle_traj.shape[1] != obstacle_count
        or filtered_obstacle_traj.shape[2] != 4
        or not np.all(np.isfinite(filtered_obstacle_traj))
    ):
        raise ValueError(
            "filtered obstacle trajectory must be finite [time, obstacle, 4] "
            f"data for {obstacle_count} obstacles; got {expected_prefix}"
        )
    if (
        true_obstacle_traj.ndim != 3
        or true_obstacle_traj.shape[1] != obstacle_count
        or true_obstacle_traj.shape[2] != 4
        or not np.all(np.isfinite(true_obstacle_traj))
    ):
        raise ValueError(
            "true obstacle trajectory must be finite [time, obstacle, 4] "
            f"data for {obstacle_count} obstacles; got "
            f"{true_obstacle_traj.shape}"
        )
    limits = (0.0, float(grid.shape[1]), 0.0, float(grid.shape[0]))
    episode_keys = {
        _episode_key(cwvl_episode),
        _episode_key(cbf_episode),
        _episode_key(core_episode),
    }
    if len(episode_keys) != 1:
        raise ValueError("CWVL, CBF-VO and CoReCBF episode keys must match")
    quality = trajectory_quality(core_steps, dt=dt)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_rows = [
        *_case_source_rows("CWVL", cwvl_steps, dt),
        *_case_source_rows("CBF-VO", cbf_steps, dt),
        *_case_source_rows("CoReCBF-QP", core_steps, dt),
    ]
    timeseries_path = output_dir / "figure2_case_timeseries.csv"
    _write_csv(timeseries_path, source_rows)
    manifest = {
        "obstacles": int(obstacle_count),
        "map": str(cbf_episode["map"]),
        "seed": int(cbf_episode["seed"]),
        "cwvl_outcome": str(cwvl_episode.get("reason", "collision")),
        "cbf_vo_outcome": str(cbf_episode.get("reason", "collision")),
        "corecbf_outcome": str(core_episode.get("reason", "goal_reached")),
        "cwvl_outcome_time_s": float(int(cwvl_episode["steps"]) * dt),
        "cbf_vo_outcome_time_s": float(int(cbf_episode["steps"]) * dt),
        "corecbf_outcome_time_s": float(int(core_episode["steps"]) * dt),
        "trajectory_limits": list(limits),
        "obstacle_horizon_steps": max(
            len(cwvl_steps), len(cbf_steps), len(core_steps)
        ),
        "trajectory_annotation_interval_s": 5.0,
        "cbf_vo_active_at_mismatch_onset": bool(
            int(cbf_episode["steps"])
            >= int(obstacle_provenance["mismatch_start_step"])
        ),
        "cwvl_active_at_mismatch_onset": bool(
            int(cwvl_episode["steps"])
            >= int(obstacle_provenance["mismatch_start_step"])
        ),
        "corecbf_active_at_mismatch_onset": bool(
            int(core_episode["steps"])
            >= int(obstacle_provenance["mismatch_start_step"])
        ),
        "mismatch_precedes_core_goal": bool(
            int(obstacle_provenance["mismatch_start_step"])
            <= int(core_episode["steps"])
        ),
        "trajectory_processing": "recorded points; no smoothing",
        "core_quality": quality,
        "selection": selection,
        **obstacle_provenance,
    }
    if "offline_colregs_valid_events" in selection:
        valid_events = int(selection["offline_colregs_valid_events"])
        compliant_events = int(
            selection["offline_colregs_compliant_events"]
        )
        event_compliance = float(
            selection["offline_colregs_event_compliance"]
        )
        manifest.update({
            "colregs_rules": "Rules 14-15 offline event evaluation",
            "colregs_metric": "offline_rule14_15_event_compliance",
            "colregs_valid_event_count": valid_events,
            "colregs_compliant_event_count": compliant_events,
            "colregs_event_compliance": event_compliance,
            "colregs_display": (
                f"{compliant_events}/{valid_events} "
                f"({100.0 * event_compliance:.0f}%)"
            ),
            "colregs_scope_note": (
                "displayed-case event count only; "
                "not a population-level rate"
            ),
            "compound_maneuver": {
                "intervention_segments": int(
                    quality["intervention_segments"]
                ),
                "avoidance_direction_changes": int(
                    quality["avoidance_direction_changes"]
                ),
                "surge_speed_range_mps": float(
                    selection["speed_range_mps"]
                ),
                "minimum_surge_speed_mps": float(
                    min(float(row["ship_u"]) for row in core_steps)
                ),
                "yaw_total_variation": float(
                    quality["yaw_total_variation"]
                ),
            },
        })
    manifest_path = output_dir / "figure2_case_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    figure_paths = _export(
        _plot_case(
            grid=grid,
            obstacle_traj=true_obstacle_traj,
            init_pos=init_pos,
            goal=goal,
            cwvl_steps=cwvl_steps,
            cbf_steps=cbf_steps,
            core_steps=core_steps,
            limits=limits,
            dt=dt,
            strict_temporal_cutoffs=strict_temporal_cutoffs,
        ),
        output_dir,
        FIGURE2_STEM,
    )
    return {
        "figures": figure_paths,
        "manifest": manifest_path,
        "timeseries": timeseries_path,
    }


def _stream_selected_steps(
    path: Path, keys: set[tuple[str, int]]
) -> dict[tuple[str, int], list[dict[str, str]]]:
    grouped = {key: [] for key in keys}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = _episode_key(row)
            if key in grouped:
                grouped[key].append(row)
    missing = [key for key, rows in grouped.items() if not rows]
    if missing:
        raise ValueError(f"selected episodes have no step rows: {missing}")
    return grouped


def _load_unique_steps(
    prefixes: list[Path], key: tuple[str, int]
) -> list[dict[str, str]]:
    matches: list[list[dict[str, str]]] = []
    for prefix in prefixes:
        rows = []
        with Path(f"{prefix}_steps.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            for row in csv.DictReader(handle):
                if _episode_key(row) == key:
                    rows.append(row)
        if rows:
            matches.append(rows)
    if len(matches) != 1:
        raise ValueError(
            f"expected one step series for {key}, found {len(matches)}"
        )
    rows = sorted(matches[0], key=lambda row: int(row["step"]))
    steps = [int(row["step"]) for row in rows]
    if len(steps) != len(set(steps)):
        raise ValueError(f"duplicate step rows for {key}")
    return rows


def load_approved_figure2_case(repo_root: Path) -> dict[str, Any]:
    repo_root = Path(repo_root).resolve()
    source_dir = repo_root / FIGURE2_SOURCE_RELATIVE
    manifest = json.loads(
        (source_dir / "figure2_case_manifest.json").read_text(encoding="utf-8")
    )
    quality = manifest["core_quality"]
    required = {
        "obstacles": APPROVED_CASE_OBSTACLES,
        "map": APPROVED_CASE_MAP,
        "seed": APPROVED_CASE_SEED,
        "cwvl_outcome": "dynamic_obs",
        "cbf_vo_outcome": "dynamic_obs",
        "corecbf_outcome": "goal_reached",
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"approved Figure 2 manifest {key} must be {expected!r}"
            )
    quality_requirements = {
        "yaw_total_variation": 30.751078564673662,
        "chatter_fraction": 0.01644736842105263,
        "avoidance_direction_changes": 5,
        "reverse_fraction": 0.0,
    }
    for key, expected in quality_requirements.items():
        actual = quality.get(key)
        if isinstance(expected, float):
            valid = np.isclose(float(actual), expected, rtol=0.0, atol=1e-12)
        else:
            valid = actual == expected
        if not valid:
            raise ValueError(
                f"approved Figure 2 quality {key} must be {expected!r}"
            )

    rows = _read_csv(source_dir / "figure2_case_timeseries.csv")
    traces = {
        method: [row for row in rows if row.get("method") == method]
        for method in ("CWVL", "CBF-VO", "CoReCBF-QP")
    }
    if any(not trace for trace in traces.values()):
        raise ValueError("approved Figure 2 timeseries lacks a required method")
    for trace in traces.values():
        for row in trace:
            row["civo_shield_changed"] = row.get("intervened", "0")
            row["vo_cbf_fallback"] = row.get("fallback", "0")

    map_path = (
        repo_root
        / "simple_boat/assets/eval10_paired_standard_t1024_20260727"
        / APPROVED_CASE_MAP
    )
    recorded_cache = Path(manifest["kf_cache_path"])
    cache_path = (
        repo_root
        / "results/kf_cache"
        / recorded_cache.parent.parent.name
        / recorded_cache.parent.name
        / recorded_cache.name
    )
    with np.load(cache_path, allow_pickle=False) as cache:
        filtered_obstacle_traj = np.transpose(
            np.asarray(cache["dyn_hat_world"], dtype=float), (1, 0, 2)
        )

    def episode(method: str, outcome: str, *, collision: int) -> dict[str, Any]:
        trace = traces[method]
        return {
            "map": APPROVED_CASE_MAP,
            "seed": APPROVED_CASE_SEED,
            "steps": len(trace),
            "reason": outcome,
            "collision": collision,
            "strict_success": int(collision == 0),
            "controller_failure": 0,
        }

    obstacle_provenance = {
        "obstacle_trajectory_source": "kf_replay_cache",
        "kf_cache_hit": True,
        "kf_cache_path": str(cache_path.relative_to(repo_root)),
        "filtered_obstacle_shape": list(filtered_obstacle_traj.shape),
        "mismatch_start_step": int(manifest["mismatch_start_step"]),
        "mismatch_end_step": int(manifest["mismatch_end_step"]),
    }
    return {
        "map_path": map_path,
        "obstacle_count": APPROVED_CASE_OBSTACLES,
        "cwvl_episode": episode("CWVL", manifest["cwvl_outcome"], collision=1),
        "cbf_episode": episode("CBF-VO", manifest["cbf_vo_outcome"], collision=1),
        "core_episode": episode(
            "CoReCBF-QP", manifest["corecbf_outcome"], collision=0
        ),
        "cwvl_steps": traces["CWVL"],
        "cbf_steps": traces["CBF-VO"],
        "core_steps": traces["CoReCBF-QP"],
        "filtered_obstacle_traj": filtered_obstacle_traj,
        "obstacle_provenance": obstacle_provenance,
        "selection": dict(manifest["selection"]),
        "strict_temporal_cutoffs": True,
    }


def write_current_case_bundle(
    repo_root: Path,
    output_dir: Path,
    *,
    obstacle_count: int = APPROVED_CASE_OBSTACLES,
    case_map: str = APPROVED_CASE_MAP,
    case_seed: int = APPROVED_CASE_SEED,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    requested = (int(obstacle_count), str(case_map), int(case_seed))
    approved = (
        APPROVED_CASE_OBSTACLES,
        APPROVED_CASE_MAP,
        APPROVED_CASE_SEED,
    )
    if requested == approved:
        return write_case_bundle_from_records(
            **load_approved_figure2_case(repo_root), output_dir=output_dir
        )

    key = (str(case_map), int(case_seed))
    sources = current_case_sources(repo_root, obstacle_count)
    cwvl_episode = _load_unique_episode(sources["cwvl"], key)
    cbf_episode = _load_unique_episode(sources["cbf_vo"], key)
    core_episode = _load_unique_episode(sources["full_corecbf"], key)
    cwvl_steps = _load_unique_steps(sources["cwvl"], key)
    cbf_steps = _load_unique_steps(sources["cbf_vo"], key)
    core_steps = _load_unique_steps(sources["full_corecbf"], key)
    quality = trajectory_quality(core_steps)
    surge = np.asarray([float(row["ship_u"]) for row in core_steps])
    speed_range_mps = float(np.max(surge) - np.min(surge))
    min_surge_mps = float(np.min(surge))
    qualify_current_case({
        "map": key[0],
        "seed": key[1],
        "cwvl_episode": cwvl_episode,
        "cbf_episode": cbf_episode,
        "core_episode": core_episode,
        "core_quality": quality,
        "speed_range_mps": speed_range_mps,
        "min_surge_mps": min_surge_mps,
    })
    if len(sources["cbf_vo"]) != 1:
        raise ValueError("current case requires one CBF-VO source prefix")
    cbf_prefix = sources["cbf_vo"][0]
    resolved_config_path = Path(f"{cbf_prefix}_resolved_config.json")
    resolved = json.loads(resolved_config_path.read_text(encoding="utf-8"))
    map_path = Path(resolved["scenario_dir"]) / key[0]
    filtered_obstacle_traj, obstacle_provenance = (
        _load_filtered_obstacle_trajectory(
            map_path=map_path,
            resolved_config_path=resolved_config_path,
            seed=key[1],
        )
    )
    selection = {
        "selection_mode": "explicit_existing_map",
        "selection_basis": (
            "same existing map; CWVL and CWVL+CBF-VO collision; current "
            "CWVL+CoReCBF-QP success; no sustained reverse; compound maneuver"
        ),
        "speed_range_mps": speed_range_mps,
        "min_surge_mps": min_surge_mps,
        "cwvl_source_prefixes": [str(path) for path in sources["cwvl"]],
        "cbf_vo_source_prefixes": [
            str(path) for path in sources["cbf_vo"]
        ],
        "core_source_prefixes": [
            str(path) for path in sources["full_corecbf"]
        ],
    }
    return write_case_bundle_from_records(
        map_path=map_path,
        obstacle_count=obstacle_count,
        cwvl_episode=cwvl_episode,
        cbf_episode=cbf_episode,
        core_episode=core_episode,
        cwvl_steps=cwvl_steps,
        cbf_steps=cbf_steps,
        core_steps=core_steps,
        filtered_obstacle_traj=filtered_obstacle_traj,
        obstacle_provenance=obstacle_provenance,
        selection=selection,
        output_dir=output_dir,
    )


def write_case_bundle(
    report_path: Path,
    output_dir: Path,
    *,
    obstacle_counts: tuple[int, ...] = (9, 10),
    case_map: str | None = None,
    case_seed: int | None = None,
) -> dict[str, Any]:
    if (case_map is None) != (case_seed is None):
        raise ValueError("case_map and case_seed must be provided together")
    report = _load_paper_report(report_path)
    candidates = []
    candidate_counts = {}
    prefix_by_count = {}
    for count in obstacle_counts:
        prefixes = report["protocol"]["source_prefixes"][str(count)]
        prefix_by_count[count] = prefixes
        cwvl_episodes = _read_csv(Path(f"{prefixes['cwvl']}_episodes.csv"))
        cbf_episodes = _read_csv(Path(f"{prefixes['cbf_vo']}_episodes.csv"))
        core_episodes = _read_csv(Path(
            f"{prefixes['full_corecbf']}_episodes.csv"
        ))
        cwvl_index = {_episode_key(row): row for row in cwvl_episodes}
        core_index = {_episode_key(row): row for row in core_episodes}
        raw = []
        for cbf_episode in cbf_episodes:
            key = _episode_key(cbf_episode)
            cwvl_episode = cwvl_index.get(key)
            core_episode = core_index.get(key)
            if cwvl_episode is None or core_episode is None:
                raise ValueError(f"paired episode missing for {key}")
            if (
                int(cwvl_episode["collision"]) == 1
                and int(cbf_episode["collision"]) == 1
                and int(core_episode["strict_success"]) == 1
                and int(core_episode["steps"])
                >= int(core_episode["burst_start_step"])
                and int(cwvl_episode.get("controller_failure", 0)) == 0
                and int(cbf_episode.get("controller_failure", 0)) == 0
                and int(core_episode.get("controller_failure", 0)) == 0
            ):
                raw.append((key, cwvl_episode, cbf_episode, core_episode))
        candidate_counts[str(count)] = len(raw)
        core_steps = _stream_selected_steps(
            Path(f"{prefixes['full_corecbf']}_steps.csv"),
            {key for key, _, _, _ in raw},
        )
        for key, cwvl_episode, cbf_episode, core_episode in raw:
            candidates.append({
                "obstacles": count,
                "map": key[0],
                "seed": key[1],
                "core_steps": int(core_episode["steps"]),
                "core_path_efficiency": float(core_episode["path_efficiency"]),
                "core_min_clearance": float(core_episode["min_actual_distance"]),
                "core_quality": trajectory_quality(core_steps[key]),
                "cwvl_episode": cwvl_episode,
                "cbf_episode": cbf_episode,
                "core_episode": core_episode,
                "core_step_rows": core_steps[key],
            })
    if case_map is None:
        selected = select_representative_case(candidates)
        selection_mode = "representative"
    else:
        matches = [
            row for row in candidates
            if str(row["map"]) == str(case_map)
            and int(row["seed"]) == int(case_seed)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"requested paired counterexample not found: {case_map}, seed {case_seed}"
            )
        selected = matches[0].copy()
        if not bool(selected["core_quality"]["eligible"]):
            raise ValueError("requested case does not pass trajectory quality criteria")
        selected["representative_score"] = None
        selection_mode = "explicit"
    count = int(selected["obstacles"])
    key = (str(selected["map"]), int(selected["seed"]))
    prefixes = prefix_by_count[count]
    cwvl_steps = _stream_selected_steps(
        Path(f"{prefixes['cwvl']}_steps.csv"), {key}
    )[key]
    cbf_steps = _stream_selected_steps(
        Path(f"{prefixes['cbf_vo']}_steps.csv"), {key}
    )[key]
    resolved = json.loads(
        Path(f"{prefixes['cbf_vo']}_resolved_config.json").read_text(
            encoding="utf-8"
        )
    )
    scenario_dir = Path(resolved["scenario_dir"])
    map_path = scenario_dir / str(selected["map"])
    resolved_config_path = Path(f"{prefixes['cbf_vo']}_resolved_config.json")
    filtered_obstacle_traj, obstacle_provenance = (
        _load_filtered_obstacle_trajectory(
            map_path=map_path,
            resolved_config_path=resolved_config_path,
            seed=key[1],
        )
    )
    selection = {
        "selection_mode": selection_mode,
        "representative_score": (
            None
            if selected["representative_score"] is None
            else float(selected["representative_score"])
        ),
        "candidate_counts": candidate_counts,
        "eligible_candidates": sum(
            bool(row["core_quality"]["eligible"]) for row in candidates
        ),
        "selection_basis": (
            "CWVL and CBF-VO collision; full CoReCBF-QP strict success; "
            "mismatch before goal; no long stop/reverse; repeated interventions "
            "and Rules 14-15 evidence"
        ),
        "intervention_segments": int(
            selected["core_quality"]["intervention_segments"]
        ),
    }
    return write_case_bundle_from_records(
        map_path=map_path,
        obstacle_count=count,
        cwvl_episode=selected["cwvl_episode"],
        cbf_episode=selected["cbf_episode"],
        core_episode=selected["core_episode"],
        cwvl_steps=cwvl_steps,
        cbf_steps=cbf_steps,
        core_steps=selected["core_step_rows"],
        filtered_obstacle_traj=filtered_obstacle_traj,
        obstacle_provenance=obstacle_provenance,
        selection=selection,
        output_dir=output_dir,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figure1-only", action="store_true")
    mode.add_argument("--figure2-only", action="store_true")
    parser.add_argument(
        "--case-obstacles",
        type=int,
        nargs="+",
        default=(APPROVED_CASE_OBSTACLES,),
    )
    parser.add_argument("--case-map", default=APPROVED_CASE_MAP)
    parser.add_argument("--case-seed", type=int, default=APPROVED_CASE_SEED)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = repo_root / FIGURE1_OUTPUT_RELATIVE
    elif not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    if not args.figure2_only:
        current_report = load_canonical_figure1_report(repo_root)
        results = write_results_bundle(current_report, output_dir)
        print(f"[DONE] results: {results['figures'][0]}")
    if args.figure1_only:
        return 0
    if len(args.case_obstacles) != 1:
        raise ValueError("current Figure 2 requires exactly one obstacle count")
    case = write_current_case_bundle(
        repo_root,
        output_dir,
        obstacle_count=int(args.case_obstacles[0]),
        case_map=args.case_map,
        case_seed=args.case_seed,
    )
    print(f"[DONE] case: {case['figures'][0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
