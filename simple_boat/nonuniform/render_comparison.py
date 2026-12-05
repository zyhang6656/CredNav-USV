"""Replay recorded nonuniform runs, including failures, without loading policies.

Run ``python -m simple_boat.nonuniform.render_comparison`` for the eight-method
obs10/map_000 comparison. A CSV step k is post-integration state k and is paired
with truth trajectory index k. Finished panels freeze including target vessels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
LABELS = {"ppo": "PPO", "hetero_ppo": "Hetero-PPO", "cwvl": "CWVL",
          "cbf_vo": "CBF-VO", "corecbf": "CoreCBF", "drl_vo": "DRL-VO",
          "lag_u": "Lag-U", "colregs_mpcc": "COLREGS-MPCC"}
COLORS = ["#377eb8", "#e41a1c", "#4daf4a", "#984ea3", "#ff7f00",
          "#a65628", "#f781bf", "#666666", "#17a5a5", "#8f9400"]


def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Recording:
    method: str
    episode: dict
    states: np.ndarray
    episodes_path: Path
    steps_path: Path

    @property
    def terminal(self):
        return len(self.states) - 1


def load_recording(method, episodes_path, steps_path, map_name, seed, scene):
    episodes = [r for r in rows(episodes_path) if r["map"] == map_name and int(r["seed"]) == seed]
    if len(episodes) != 1:
        raise ValueError(f"{method}: expected exactly one episode for {map_name}, seed {seed}")
    episode = episodes[0]
    if episode.get("method", method) != method:
        raise ValueError(f"{method}: episode method differs")
    steps = rows(steps_path)
    count = int(episode["steps"])
    if count < 0 or len(steps) != count:
        raise ValueError(f"{method}: incomplete step recording")
    truth = scene["dyn_traj"]
    states = scene["otter_states"]
    if truth.ndim != 3 or states.shape[:2] != truth.shape[:2] or len(truth) <= count:
        raise ValueError("truth trajectories do not cover recorded steps")
    if not np.allclose(states[:, :, :2], truth[:, :, :2], atol=1e-5):
        raise ValueError("truth positions disagree between dyn_traj and otter_states")
    own = [[*np.asarray(scene["init_pos"]).reshape(2), float(scene["init_psi"]), 0, 0, 0]]
    for k, row in enumerate(steps, 1):
        if row["map"] != map_name or int(row["seed"]) != seed:
            raise ValueError(f"{method}: mixed map or seed in steps")
        if int(row["step"]) != k:
            raise ValueError(f"{method}: non-contiguous steps at {k}")
        own.append([float(row[f"ship_{key}"]) for key in ("x", "y", "psi", "u", "v", "r")])
    own = np.asarray(own)
    if not np.isfinite(own).all() or not np.isfinite(states[:count + 1, :, :3]).all():
        raise ValueError("nonfinite vessel positions or heading")
    return Recording(method, episode, own, Path(episodes_path), Path(steps_path))


def frame_steps(terminals, stride):
    if stride < 1 or not terminals:
        raise ValueError("positive stride and at least one recording required")
    return sorted(set(range(0, max(terminals) + 1, stride)) | set(terminals))


def panel_state(recording, scene, common_step):
    step = min(common_step, recording.terminal)
    return {"step": step, "done": step == recording.terminal,
            "ship_state": recording.states[step], "path": recording.states[:step + 1, :2],
            "targets": scene["otter_states"][step, :, :3]}


def font(size, bold=False):
    for path in [Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def outcome(episode):
    for key, label in [("collision", "COLLISION"), ("controller_failure", "CONTROLLER FAILURE"),
                       ("goal_reached", "GOAL"), ("timeout", "TIMEOUT")]:
        if str(episode.get(key, "0")).lower() in ("1", "true"):
            return label
    return str(episode.get("reason", "TERMINATED")).upper()


def draw_panel(recording, scene, common_step, dt, stride=5, fps=10):
    state = panel_state(recording, scene, common_step)
    im = Image.new("RGB", (480, 480), "#f8fafc")
    draw = ImageDraw.Draw(im)
    draw.text((18, 10), LABELS.get(recording.method, recording.method), fill="#102b44", font=font(22, True))
    draw.text((287, 18), f"dt {dt:g}s / fps {fps} / stride {stride}", fill="#455469", font=font(11))
    title = f"t = {state['step'] * dt:.1f} s  |  step {state['step']}  |  {dt * stride * fps:g}x playback"
    draw.text((18, 39), title, fill="#455469", font=font(15))
    height, width = scene["grid"].shape
    left, top, side = 40, 76, 400
    def xy(point):
        return (left + (float(point[0]) + .5) / width * side,
                top + side - (float(point[1]) + .5) / height * side)
    # The environment uses imshow(origin='lower'): integer coordinates are cell centers.
    grid = np.asarray(scene["grid"])
    for iy, ix in np.argwhere(grid > 0):
        a, b = xy((ix - .5, iy + .5)), xy((ix + .5, iy - .5))
        draw.rectangle((*a, *b), fill="#d0d6dc")
    draw.rectangle((left, top, left + side, top + side), outline="#9aabb8", width=1)
    for tick in range(0, min(width, height), 8):
        px, py = xy((tick, tick))
        draw.line((px, top, px, top + side), fill="#e4e9ee")
        draw.line((left, py, left + side, py), fill="#e4e9ee")
        draw.text((px - 5, top + side - 16), str(tick), fill="#718096", font=font(11))
        draw.text((left - 21, py - 7), str(tick), fill="#718096", font=font(11))
    goal = xy(scene["goal"])
    draw.ellipse((goal[0]-8, goal[1]-8, goal[0]+8, goal[1]+8), outline="#12a36d", width=3)
    draw.text((goal[0]+10, goal[1]-9), "G", fill="#078859", font=font(14, True))
    path = [xy(p) for p in state["path"]]
    if len(path) > 1:
        draw.line(path, fill="#132f47", width=3)
    def vessel(pose, color, own=False):
        x, y, heading = pose[:3]
        # Display glyph dimensions are deliberately exaggerated, not collision domains.
        verts = np.array([[.85, 0], [-.55, .36], [-.34, 0], [-.55, -.36]]) if own else np.array([[.65, 0], [.2, .22], [-.5, .22], [-.5, -.22], [.2, -.22]])
        c, s = math.cos(heading), math.sin(heading)
        world = verts @ np.array([[c, s], [-s, c]]) + np.array([x, y])
        draw.polygon([xy(p) for p in world], fill=color, outline="#102435")
    for i, target in enumerate(state["targets"]):
        color = COLORS[i % len(COLORS)]
        trail = scene["dyn_traj"][max(0, state["step"] - 50):state["step"] + 1, i, :2]
        if len(trail) > 1:
            draw.line([xy(p) for p in trail], fill=color, width=1)
        vessel(target, color)
        tx, ty = xy(target)
        draw.text((min(tx + 6, left + side - 19), max(top + 2, ty - 16)), str(i + 1), fill=color, font=font(12, True), stroke_width=1, stroke_fill="#ffffff")
    vessel(state["ship_state"], "#172d43", own=True)
    if state["done"]:
        label = f"DONE: {outcome(recording.episode)}  |  terminal t={state['step'] * dt:.1f}s"
        draw.rectangle((13, 58, 466, 78), fill="#fff0db")
        draw.text((18, 59), label, fill="#853c08", font=font(13, True))
    return im


def save_gif(images, path, timeline, dt, stride, fps):
    speed = dt * stride * fps
    durations = [max(10, round((b - a) * dt / speed * 100) * 10)
                 for a, b in zip(timeline, timeline[1:])] + [1000]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations,
                   loop=0, optimize=False, disposal=2)


def render(map_path, sources, output, *, seed=0, stride=5, fps=10, dt=.1):
    if fps < 1 or dt <= 0:
        raise ValueError("positive fps and dt required")
    map_path, output = Path(map_path), Path(output)
    with np.load(map_path, allow_pickle=False) as data:
        scene = {k: data[k].copy() for k in ("grid", "init_pos", "init_psi", "goal", "dyn_traj", "otter_states")}
    records = [load_recording(m, *paths, map_path.name, seed, scene) for m, paths in sources.items()]
    timeline = frame_steps([r.terminal for r in records], stride)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "map": str(map_path.resolve()), "map_sha256": sha256(map_path),
                "seed": seed, "dt_seconds": dt, "fps": fps, "stride": stride,
                "nominal_playback_speed": dt * stride * fps, "frame_steps": timeline,
                "terminal_hold_ms": 1000, "alignment": "CSV step k = map truth index k; initial map pose at k=0",
                "truth_source": "dyn_traj positions and otter_states headings, never estimator output",
                "freeze": "entire panel freezes at its own exact terminal step",
                "glyphs": "exaggerated vessel symbols, not collision domains; dark chevron = own ship; numbered colored hulls = truth targets",
                "target_colors": {str(i+1): COLORS[i % len(COLORS)] for i in range(scene["dyn_traj"].shape[1])},
                "renderer_sha256": sha256(__file__), "numpy_version": np.__version__,
                "episode_identity": "episode_row_sha256 hashes UTF-8 JSON with sorted keys, compact separators, ensure_ascii=True; episodes_sha256 is only the file snapshot at rendering and may change as other episodes finish",
                "pillow_version": Image.__version__, "recordings": {}}
    for rec in records:
        individual = frame_steps([rec.terminal], stride)
        images = [draw_panel(rec, scene, k, dt, stride, fps).convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for k in individual]
        save_gif(images, output / f"{rec.method}.gif", individual, dt, stride, fps)
        del images
        manifest["recordings"][rec.method] = {"label": LABELS.get(rec.method, rec.method),
            "episode_row": rec.episode,
            "episode_row_sha256": hashlib.sha256(json.dumps(rec.episode, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "episodes_csv": str(rec.episodes_path.resolve()), "episodes_sha256": sha256(rec.episodes_path),
            "steps_csv": str(rec.steps_path.resolve()), "steps_sha256": sha256(rec.steps_path),
            "terminal_step": rec.terminal, "outcome": outcome(rec.episode),
            "reason": rec.episode.get("reason"), "frame_steps": individual}
    columns = min(4, len(records))
    nrows = math.ceil(len(records) / columns)
    overview = []
    previews = {0: "first", len(timeline)//2: "middle", len(timeline)-1: "last"}
    for j, k in enumerate(timeline):
        canvas = Image.new("RGB", (columns * 400, nrows * 400 + 70), "#eaf0f5")
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 7), f"{map_path.parent.name}/{map_path.name} | seed {seed} | shared t={k * dt:.1f}s | {dt * stride * fps:g}x playback", fill="#102b44", font=font(19, True))
        for i, rec in enumerate(records):
            panel = draw_panel(rec, scene, k, dt, stride, fps).resize((400, 400), Image.Resampling.LANCZOS)
            canvas.paste(panel, ((i % columns) * 400, 37 + (i // columns) * 400))
        draw.text((15, nrows*400 + 44), "Dark chevron: own ship | numbered hulls: truth targets | DONE panels frozen | glyphs not to scale", fill="#455469", font=font(14))
        if j in previews:
            canvas.save(output / f"preview_{previews[j]}.png")
        overview.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    save_gif(overview, output / "comparison.gif", timeline, dt, stride, fps)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def default_sources(map_name="map_000.npz", obstacle_group="obs10"):
    if not obstacle_group.startswith("obs") or not obstacle_group[3:].isdigit():
        raise ValueError("obstacle group must have the form obsN")
    count = int(obstacle_group[3:])
    lower = count if count % 2 else count - 1
    result = {}
    for method in LABELS:
        branch = f"groups/obs{lower}_{lower + 1}" if method in list(LABELS)[:5] else "extended"
        folder = ROOT / "results/nonuniform_otter_v1" / branch / "pilot" / obstacle_group / method
        result[method] = (folder / "episodes.csv", folder / "steps" / Path(map_name).with_suffix(".csv"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=ROOT / "simple_boat/assets/nonuniform_otter_v1/obs10/map_000.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/nonuniform_otter_v1/gifs/obs10_map000")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    manifest = render(args.map, default_sources(args.map.name, args.map.parent.name), args.output,
                      seed=args.seed, stride=args.stride, fps=args.fps)
    print(f"Rendered {len(manifest['recordings'])} recorded methods to {args.output}")


if __name__ == "__main__":
    main()
