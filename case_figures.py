"""Render manuscript figures 7–10 and the ten-target animation."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scripts.export_map008_original_single_column import main as trajectories
from scripts.plot_map008_multi_target_qp_projection import main as projection
from scripts.plot_map008_margin_diagnostics import plot_diagnostics


def animate():
    with Path("case/figure2_case_timeseries.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    with np.load("data/generalization/obs10/map_008.npz") as data:
        targets, start, goal = (data[key] for key in ("dyn_traj", "init_pos", "goal"))
    names = ["CWVL", "CBF-VO", "CoReCBF-QP"]
    tracks = [[start[:2]] + [(float(r["ship_x"]), float(r["ship_y"])) for r in rows if r["method"] == name] for name in names]
    assert [len(t)-1 for t in tracks] == [90, 98, 270]
    frames = []
    for step in sorted({90, 98, *range(0, 271, 3)}):
        frame = Image.new("RGB", (864, 324), "#f7fafb")
        draw = ImageDraw.Draw(frame)
        for i, (name, track) in enumerate(zip(names, tracks)):
            def xy(pos):
                return (i*288+14+8*pos[0], 287-8*pos[1])
            t = min(step, len(track)-1)
            draw.text((i*288+14, 5), name if i==0 else "CWVL + "+name, fill="#172c40")
            draw.rectangle([xy((0,32)),xy((32,0))], outline="#8798a5")
            draw.line([xy(p) for p in track[:t+1]]*2 if t==0 else [xy(p) for p in track[:t+1]], fill="#00746e", width=2)
            for p in targets[t]:
                draw.circle(xy(p), 3, fill="#b9703e")
            draw.circle(xy(goal), 5, outline="#00746e", width=2)
            draw.circle(xy(track[t]), 4, fill="#005d75")
            status = ("Goal reached" if i==2 else "Collision") if t==len(track)-1 else "Navigating"
            draw.text((i*288+14,297), f"{t/10:.1f} s   {status}", fill="#172c40")
        frames.append(frame)
    out = Path("docs/assets/ten-target.gif")
    out.parent.mkdir(parents=True,exist_ok=True)
    frames[0].save(out,save_all=True,append_images=frames[1:],loop=0,duration=[100]*(len(frames)-1)+[1200])


if __name__ == "__main__":
    folder = Path("case/figures")
    folder.mkdir(exist_ok=True)
    trajectories(folder/"fig07", folder/"fig08")
    projection(output_stem=folder/"fig09")
    plot_diagnostics(Path("case"), output_stem=folder/"fig10")
    animate()
