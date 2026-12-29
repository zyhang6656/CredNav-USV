"""Vessel geometry and trajectory plotting for the ten-target case."""
from __future__ import annotations
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np


CWVL_COLOR = "#484878"
CBF_COLOR = "#7884B4"
CORE_COLOR = "#C96573"
GAIN_COLOR = "#2E8B57"
NEUTRAL_COLOR = "#737373"
OWNSHIP_COLOR = "#D13F32"
BOAT_LENGTH_FRACTION = 0.08
BOAT_LABEL_FONT_SIZE = 4.2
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


def _path_xy(
    steps: list[dict[str, Any]], init_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([float(init_pos[0]), *[float(row["ship_x"]) for row in steps]])
    y = np.asarray([float(init_pos[1]), *[float(row["ship_y"]) for row in steps]])
    return x, y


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
