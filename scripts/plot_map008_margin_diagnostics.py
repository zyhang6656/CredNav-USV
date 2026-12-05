"""Single-column safety margins and CBF-VO relaxation on the matched map008 encounter."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_diagnostics(dest, output_stem=None):
    log = Path("case/margins.json")
    records = json.loads(log.read_bytes())
    with (dest / "map008_qp_diagnostics.csv").open(encoding="utf-8-sig") as stream:
        vo = [row for row in csv.DictReader(stream) if row["method"] == "CBF-VO"]
    end = float(vo[-1]["t_clearance"])
    times = np.array([float(row["t_control"]) for row in vo])
    slack = np.array([float(row["slack"]) for row in vo])
    fallback = np.array([row["fallback"] == "True" for row in vo])
    valid = np.array([int(row["vo_rows"]) > 0 for row in vo]) & ~fallback
    assert np.array_equal(np.isfinite(slack), valid) and np.isclose(end, 9.8)
    assert len(records) == 270 and (slack > 1e-7).sum() == 49
    step = np.array([row["step"] for row in records])
    plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic",
                         "mathtext.cal": "Times New Roman:italic", "mathtext.fallback": None,
                         "font.size": 8, "axes.linewidth": .65,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.85), sharex=True, height_ratios=[1, 1, 1.18], layout="constrained")
    core_color = "#A35061"
    blue = "#426B82"
    for ax, key, label in zip(axes[:2], ["min_H", "min_F"],
                              [r"Minimum $H_i$", r"Joint margin $\mathcal{F}_N$"]):
        values = np.array([row[key] for row in records], dtype=float)
        ax.plot(.1 * (step - 1), values, color=core_color, lw=.95)
        ax.axhline(0, color=".4", ls="--", lw=.65)
        ax.set_ylabel(label)

    ax = axes[-1]

    ax.plot(times, slack, color=blue, lw=1.05)
    isolated = valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]
    ax.plot(times[isolated], slack[isolated], ".", color=blue, ms=2.5)
    zero = slack == 0
    ax.scatter(times[zero], slack[zero], s=10, edgecolors=blue, facecolors="white",
               linewidths=.65, zorder=3)
    ax.set(xlim=(0, 27), ylim=(-.015, .28), xticks=[0, 5, 10, 15, 20, 25],
           yticks=[0, .1, .2], ylabel="Max. VO slack", xlabel="Time (s)")
    ax.axvline(end, ymin=0, ymax=.66, color=".58", ls="--", lw=.7)
    ax.annotate(f"Collision ({end:.1f} s)", xy=(end, .64),
                xycoords=ax.get_xaxis_transform(), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=7, color=".35")
    axes[0].legend([ax.lines[0], axes[0].lines[0]], ["CBF-VO", "Proposed CoReCBF-QP"],
                   loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=2,
                   frameon=False, fontsize=8, handlelength=2.2,
                   handletextpad=.55, columnspacing=1.8, borderaxespad=0)
    for panel in axes:
        panel.yaxis.set_label_coords(-.125, .5)
        panel.yaxis.label.set_verticalalignment("center")
        panel.yaxis.label.set_rotation_mode("anchor")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    centers = [ax.yaxis.label.get_window_extent(renderer).get_points()[:, 0].mean()
               for ax in axes]
    assert np.ptp(centers) < .5
    for ext in ("pdf", "png"):
        fig.savefig((output_stem or dest / "case_obs10_feasibility_diagnostics").with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    dest = next(Path("results").glob("*/*/3*/**/map008_qp_diagnostics.csv")).parent
    plot_diagnostics(dest)
