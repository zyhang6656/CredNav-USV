"""Score COLREGs events from an evaluated episode and its step log."""

from pathlib import Path


from simple_boat.evaluation.colregs_event_compliance import episode_series_from_rows, evaluate_episode


def true_episode_series(rows, map_path, *, expected_steps):
    """The recorder is post-step: ownship step k pairs with dyn_traj[k]."""
    if [int(r['step']) for r in rows] != list(range(1, int(expected_steps)+1)):
        raise ValueError('incomplete or noncontiguous episode step records')
    if any(str(r['map']) != Path(map_path).name for r in rows):
        raise ValueError('recorded map identity mismatch')
    series = episode_series_from_rows(rows, Path(map_path))
    if series.target_boundary_hold_samples:
        raise ValueError('test trajectory exhausted before recorded episode steps')
    return series


def score_episode(row, logs, count, method):

    path = Path(row["map"])
    steps = [
        dict(
            zip(
                ("ship_x", "ship_y", "ship_psi", "ship_u", "ship_v", "ship_r"),
                s["ship"],
            ),
            step=s["step"],
            action_yaw=s["action"][1],
            map=path.name,
            seed=row["episode_seed"],
        )
        for s in logs
    ]
    assert len(steps) == row["steps"]
    if not steps:
        return []
    series = true_episode_series(steps, path, expected_steps=row["steps"])
    return evaluate_episode(series, method, count, terminal_reason=row["reason"])
