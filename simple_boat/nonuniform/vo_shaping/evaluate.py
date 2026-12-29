"""Evaluation outcomes and CSV output."""
import csv
from pathlib import Path

import numpy as np


def safety_outcome(row):
    """Apply identical endpoint and all-episode clearance definitions to every arm."""
    reason = str(row['reason']).strip().lower()
    collision = reason in {'collision','static_obs','dynamic_obs','out_of_bounds'}
    timeout = reason in {'max_steps','scenario_end','timeout'}
    if reason not in {'goal_reached','controller_failure'} and not collision and not timeout:
        raise ValueError(f'unexpected terminal reason: {reason}')
    clearance = float(row['min_actual_distance'])
    if not np.isfinite(clearance):
        raise ValueError('nonfinite episode minimum clearance')
    return dict(strict_success=int(reason=='goal_reached' and not collision and clearance>=2),
                collision=int(collision), unsafe_near_miss=int(not collision and clearance<2),
                timeout=int(timeout))


def write_csv(path, rows, fallback=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys([*fallback, *(k for r in rows for k in r)]))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
