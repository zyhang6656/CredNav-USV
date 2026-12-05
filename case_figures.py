"""Render manuscript figures 7–10 and the ten-target animation."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.patches import Patch
from scripts.plot_corecbf_cbf_vo_paper_figures import OWNSHIP_COLOR, OBSTACLE_COLORS, _add_boat_model
from scripts.export_map008_original_single_column import main as trajectories
from scripts.plot_map008_multi_target_qp_projection import main as projection
from scripts.plot_map008_margin_diagnostics import plot_diagnostics


def animate():
    with Path("case/figure2_case_timeseries.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    with np.load("data/generalization/obs10/map_008.npz") as data:
        targets = data["otter_states"][:, :, :3]
        initial = (*data["init_pos"][:2], data["init_psi"].item())
        goal = data["goal"]
    names = ["CWVL", "CBF-VO", "CoReCBF-QP"]
    tracks = []
    for name in names:
        poses = [(float(r["ship_x"]), float(r["ship_y"]), float(r["ship_psi"]))
                 for r in rows if r["method"] == name]
        tracks.append(np.array([initial, *poses]))
    assert [len(t)-1 for t in tracks] == [90, 98, 270]
    colors = [OWNSHIP_COLOR, *OBSTACLE_COLORS[:10]]
    labels = ["OS", *(f"TS{i}" for i in range(1, 11))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.65), dpi=100)
    fig.subplots_adjust(left=.045, right=.99, bottom=.20, top=.87, wspace=.13)
    fig.legend([Patch(facecolor=c, edgecolor="#333333", linewidth=.5) for c in colors],
               labels, loc="lower center", ncol=11, fontsize=9, frameon=False)
    panels = []
    for i, (ax, track) in enumerate(zip(axes, tracks)):
        ax.set(xlim=(0, 32), ylim=(0, 32), aspect="equal", xlabel="East (m)",
               xticks=[0, 10, 20, 30], yticks=[0, 10, 20, 30])
        if i == 0:
            ax.set_ylabel("North (m)")
        ax.grid(color="#e7ebed", linewidth=.6)
        ax.plot(*goal[:2], marker="*", markersize=11, color="#202020")
        ax.set_title(names[i] if i == 0 else "CWVL + " + names[i], fontsize=13, pad=22)
        status = ax.text(.5, 1.02, "", transform=ax.transAxes, ha="center", fontsize=9)
        vessels = []
        for j, color in enumerate(colors):
            poses = track if j == 0 else targets[:, j-1]
            trail, = ax.plot([], [], color=color, linewidth=1.4 if j == 0 else .9)
            _add_boat_model(ax, x=0, y=0, heading=0, color=color, time_label=None, length=1.85)
            vessels.append((poses, trail, ax.patches[-1]))
        panels.append((ax, status, vessels))
    frames = []
    steps = sorted({90, 98, *range(0, 271, 3)})
    for step in steps:
        for i, (ax, status, vessels) in enumerate(panels):
            end = len(tracks[i])-1
            t = min(step, end)
            outcome = ("Goal reached" if i == 2 else "Collision") if t == end else "Navigating"
            status.set_text(f"{t/10:.1f} s   |   {outcome}")
            for poses, trail, hull in vessels:
                x, y, heading = poses[t]
                trail.set_data(poses[:t+1, 0], poses[:t+1, 1])
                hull.set_transform(Affine2D().rotate(heading).translate(x, y) + ax.transData)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)
    out = Path("docs/assets/ten-target.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    durations = [round((b-a)*100/3) for a, b in zip(steps, steps[1:])] + [1500]
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0, duration=durations)


if __name__ == "__main__":
    folder = Path("case/figures")
    folder.mkdir(exist_ok=True)
    trajectories(folder/"fig07", folder/"fig08")
    projection(output_stem=folder/"fig09")
    plot_diagnostics(Path("case"), output_stem=folder/"fig10")
    animate()
