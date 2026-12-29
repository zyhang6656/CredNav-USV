"""Keep previously selected targets within the shield distance."""
import numpy as np
from math import hypot
from simple_boat.safety.corecbf.env_adapter import CoreCBFEnvAdapter
from simple_boat.safety.corecbf.target_selection import retained_ids

def install_retention():
    original = CoreCBFEnvAdapter.snapshot

    def snapshot(adapter):
        previous = tuple(adapter.target_ids or ())
        _, confidence = original(adapter)
        env = adapter.env
        distances = {
            i: hypot(e["dx"], e["dy"]) for i, e in env.obstacle_estimates.items()
        }
        adapter.target_ids = retained_ids(
            adapter.target_ids, previous, distances, env.civo_shield_distance
        )
        return np.asarray(
            [env.dyn_hat_world[i][env.dyn_step] for i in adapter.target_ids]
        ).reshape(-1, 4), confidence

    CoreCBFEnvAdapter.snapshot = snapshot
