"""Build and plot the validated obs3-10 latency-component table."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_NAME = "corecbf_qp_latency_obs3_10_20maps_highp_pcores_r2_20260811"
DEFAULT_BUNDLE = REPO_ROOT / "runs" / BUNDLE_NAME
DEFAULT_TABLE = DEFAULT_BUNDLE / "latency_breakdown_final.csv"
DEFAULT_FIGURE = REPO_ROOT / "docs" / "output" / "latency_breakdown_obs3_10"
METHODS = ("cwvl", "cbf_vo", "corecbf")
COMPONENTS = (
    "filter_ms",
    "trust_ms",
    "observation_ms",
    "policy_ms",
    "safety_filter_ms",
    "actuator_mapping_ms",
)
FIELDS = (
    "obstacles",
    "method",
    "episodes",
    "steps",
    *COMPONENTS,
    "control_total_ms",
    "source_steps_sha256",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_source_hashes(bundle: Path, source: dict) -> tuple[Path, Path, Path, Path]:
    prefix = bundle / source["prefix"]
    paths = {
        "episodes": Path(f"{prefix}_episodes.csv"),
        "steps": Path(f"{prefix}_steps.csv"),
        "summary": Path(f"{prefix}_summary.json"),
        "resolved": Path(f"{prefix}_resolved_config.json"),
    }
    for label, path in paths.items():
        expected = source[f"{label}_sha256"]
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"invalid canonical {label} source: {path}")
    return paths["episodes"], paths["steps"], paths["summary"], paths["resolved"]


def _mean(values: list[float]) -> float:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("latency column is empty or non-finite")
    return math.fsum(values) / len(values)


def _build_row(bundle: Path, source: dict) -> dict:
    episodes_path, steps_path, summary_path, resolved_path = _validate_source_hashes(bundle, source)
    with episodes_path.open(encoding="utf-8", newline="") as handle:
        episode_rows = list(csv.DictReader(handle))
    with steps_path.open(encoding="utf-8", newline="") as handle:
        step_rows = list(csv.DictReader(handle))
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    env_kwargs = resolved.get("env_kwargs", {})
    if env_kwargs.get("filter_execution_mode") != "online_exact":
        raise ValueError(f"source is not online_exact: {resolved_path}")
    if resolved.get("cache_mode") != "read_strict" or env_kwargs.get("kf_cache_mode") != "read_strict":
        raise ValueError(f"source is not read_strict: {resolved_path}")
    if len(episode_rows) != 20 or {int(row["seed"]) for row in episode_rows} != set(range(20)):
        raise ValueError(f"unexpected episode set: {episodes_path}")
    if any(str(row.get("kf_cache_hit", "")).lower() != "true" for row in episode_rows):
        raise ValueError(f"KF cache reference was not available for every episode: {episodes_path}")
    if not step_rows:
        raise ValueError(f"empty step source: {steps_path}")
    if any(str(row.get("cache_exact_match", "")).lower() != "true" for row in step_rows):
        raise ValueError(f"online KF did not match the final cache reference: {steps_path}")

    values = {column: [float(row[column]) for row in step_rows] for column in (*COMPONENTS, "control_total_ms")}
    for index, total in enumerate(values["control_total_ms"]):
        component_total = math.fsum(values[column][index] for column in COMPONENTS)
        if not math.isclose(total, component_total, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"component sum mismatch in {steps_path} row {index + 2}")

    means = {column: _mean(column_values) for column, column_values in values.items()}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for column, value in means.items():
        reported = float(summary[f"{column}_mean"])
        if not math.isclose(value, reported, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"summary mismatch for {column}: {summary_path}")

    return {
        "obstacles": int(source["obs"]),
        "method": source["method"],
        "episodes": len(episode_rows),
        "steps": len(step_rows),
        **means,
        "source_steps_sha256": source["steps_sha256"],
    }


def build_rows(bundle: Path = DEFAULT_BUNDLE) -> list[dict]:
    bundle = Path(bundle).resolve()
    if bundle.name != BUNDLE_NAME:
        raise ValueError(f"only the final canonical latency bundle is accepted: {BUNDLE_NAME}")
    validation = json.loads((bundle / "validation_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "latency_manifest.json").read_text(encoding="utf-8"))
    if validation.get("valid") is not True:
        raise ValueError("canonical latency validation did not pass")
    if tuple(validation.get("formal_methods", ())) != METHODS:
        raise ValueError("canonical latency method set is incomplete")
    if manifest.get("canonical_latency_bundle") != f"runs/{BUNDLE_NAME}":
        raise ValueError("latency manifest does not identify the final bundle")

    sources = manifest.get("formal_sources", [])
    by_key = {(int(source["obs"]), source["method"]): source for source in sources}
    expected = {(obs, method) for obs in range(3, 11) for method in METHODS}
    if len(sources) != 24 or set(by_key) != expected:
        raise ValueError("canonical latency manifest must contain exactly 24 formal sources")
    return [_build_row(bundle, by_key[(obs, method)]) for obs in range(3, 11) for method in METHODS]


def write_table(rows: list[dict], output: Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output


def render_table(table_path: Path, output_stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    with Path(table_path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 24:
        raise ValueError("validated table input must contain 24 rows")

    common_columns = [
        ("Target ships", "obstacles"),
        ("KF", "filter_ms"),
        ("Trust", "trust_ms"),
        ("Observation", "observation_ms"),
        ("RL", "policy_ms"),
    ]
    method_labels = {"cwvl": "CWVL", "cbf_vo": "CWVL + CBF-VO", "corecbf": "CWVL + CoReCBF-QP"}
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 9.4), gridspec_kw={"hspace": 0.28})
    for axis, method in zip(axes, METHODS):
        columns = [*common_columns]
        if method != "cwvl":
            columns.append(("QP", "safety_filter_ms"))
        columns.extend((("Actuator", "actuator_mapping_ms"), ("Total", "control_total_ms")))
        headers = [label for label, _ in columns]
        selected = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["obstacles"]),
        )
        table_rows = [
            [
                row[column] if column == "obstacles" else f"{float(row[column]):.3f}"
                for _, column in columns
            ]
            for row in selected
        ]
        axis.axis("off")
        axis.set_title(method_labels[method], fontsize=11, loc="left", pad=4, fontweight="bold")
        table = axis.table(
            cellText=table_rows,
            colLabels=headers,
            cellLoc="center",
            colLoc="center",
            colWidths=(
                [0.11, 0.13, 0.13, 0.17, 0.12, 0.14, 0.14]
                if method == "cwvl"
                else [0.10, 0.12, 0.12, 0.15, 0.10, 0.12, 0.12, 0.12]
            ),
            bbox=[0.02, 0.0, 0.96, 0.87],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.2)
        table.scale(1.0, 1.15)
        for (row_index, column_index), cell in table.get_celld().items():
            cell.set_edgecolor("#B8B8B8")
            cell.set_linewidth(0.45)
            if row_index == 0:
                cell.set_facecolor("#DCE6F1")
                cell.set_text_props(weight="bold")
            elif row_index % 2 == 1:
                cell.set_facecolor("#F7F9FB")
            if column_index == len(headers) - 1 and row_index > 0:
                cell.set_text_props(weight="bold")
    fig.suptitle("Component-wise control latency (ms) across target counts", fontsize=13, y=0.99)
    fig.subplots_adjust(top=0.96, bottom=0.02, left=0.02, right=0.98)

    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    with plt.rc_context({"svg.fonttype": "path"}):
        for suffix, options in ((".png", {"dpi": 300}), (".svg", {}), (".pdf", {})):
            path = output_stem.with_suffix(suffix)
            fig.savefig(path, bbox_inches="tight", facecolor="white", **options)
            outputs.append(path)
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    args = parser.parse_args()
    table = write_table(build_rows(args.bundle), args.table)
    figures = render_table(table, args.figure)
    print(table)
    for figure in figures:
        print(figure)


if __name__ == "__main__":
    main()
