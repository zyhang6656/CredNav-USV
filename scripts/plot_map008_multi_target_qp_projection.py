"""Plot the full and enlarged control-space projection for the selected map008 QP."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def main(compact=False, output_stem=None):
    source = Path("case/map008_joint_input_feasibility_step085.json")
    case = json.loads(source.read_bytes())
    matrix, rhs = np.array(case["A"]), np.array(case["b"])
    nominal, executed = np.array(case["nominal"]), np.array(case["executed"])
    lower, upper = np.array(case["lower"]), np.array(case["upper"])
    polygon = np.array(case["polygon"])
    assert case["step"] == 85 and case["target_ids"] == [0, 5, 6, 8, 9] and len(rhs) == 6
    assert min(matrix @ executed - rhs) >= -1e-12 and min(matrix @ nominal - rhs) < 0
    assert np.min(polygon @ matrix.T - rhs) >= -1e-12

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .65})
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 105/25.4 if compact else 4.5), layout="constrained")
    zoom_lo = np.maximum(lower, np.minimum(nominal, executed) - [14, 8])
    zoom_hi = np.minimum(upper, np.maximum(nominal, executed) + [16, 9])
    bounds = [(lower, upper), (zoom_lo, zoom_hi)]
    labels = [f"TS{idx + 1}" for idx in case["target_ids"]] + ["Layer 2"]
    styles = [("#A5ADB0", ":"), ("#8E9B99", "-."), ("#456D7B", "--"),
              ("#233F52", "-"), ("#98785F", "-."), ("#9F667B", ":")]
    for ax, (lo, hi) in zip(axes, bounds):
        ax.fill(*polygon.T, color="#C7DED6", label="Feasible set")
        for g, h, label, (color, style) in zip(matrix, rhs, labels, styles):
            x = np.array([lo[0], hi[0]])
            ax.plot(x, (h - g[0]*x)/g[1], ls=style, color=color, lw=1, label=label)
        ax.annotate("", xy=executed, xytext=nominal,
                    arrowprops={"arrowstyle": "->", "color": ".18", "lw": .85})
        ax.plot(*nominal, marker="x", color=".18", ms=5)
        ax.plot(*executed, marker="o", color="#9D4658", ms=4)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), ylabel="Yaw moment (N m)")
        ax.tick_params(direction="out", length=3)
    axes[0].add_patch(Rectangle(zoom_lo, *(zoom_hi-zoom_lo), fill=False,
                                edgecolor=".35", lw=.8, linestyle="-."))
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=4,
                   frameon=False, fontsize=6.8, handlelength=1.45, columnspacing=.85)
    axes[0].set_xlabel("Surge force (N)\n(a)  Joint feasible set")
    axes[1].set_xlabel(f"Surge force (N)\n(b)  Control correction at {case['time_s']:.1f} s")
    if compact:
        for ax in axes:
            ax.set_ylabel("")
        fig.supylabel("Yaw moment (N m)", fontsize=8)
        axes[0].set_xlabel("(a)  Joint feasible set")
    for name, pt, offset in [("Nominal", nominal, (5, 4)), ("Executed", executed, (5, 5))]:
        axes[1].annotate(name, pt, offset, textcoords="offset points",
                         ha="right" if offset[0] < 0 else "left", fontsize=7)
    suffix = "_compact_preview" if compact else ""
    for ext in ("pdf", "png"):
        fig.savefig((output_stem or source.with_name(f"map008_multi_target_qp_projection{suffix}")).with_suffix(f".{ext}"), dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
