"""Independent estimated-state COLREGs and finite-horizon VO shaping.

The rule classifier retains its original risk gating and exemptions. Only the
aggregation changes: eligible severity is not multiplied by collision risk.
"""
from dataclasses import dataclass
import math
import numpy as np

from simple_boat.nonuniform.training.colregs import ColregsConfig, EncounterReward


@dataclass(frozen=True)
class VOShapeConfig:
    direction_weight: float = 1.8
    vo_weight: float = 1.0
    horizon: float = 12.0
    response_time: float = 0.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.horizon <= 0:
            raise ValueError('horizon must be positive')


class VOShapeReward:
    def __init__(self, config=None):
        self.config = VOShapeConfig(**config) if isinstance(config, dict) else config or VOShapeConfig()
        self.encounter_reward = EncounterReward(ColregsConfig(response_time=self.config.response_time))

    def reset(self):
        self.encounter_reward.reset()

    def update(self, own, targets, dt, radius):
        """Use current world-frame estimates and own [x,y,heading,u,v].

        `radius` is the physical summed hull radius. VO occupancy is binary,
        aggregated by max, over the closed time interval [0, horizon].
        Linear prediction uses only the current estimated relative velocity;
        the closest point of that finite segment determines collision occupancy.
        Current overlaps count even for stationary or separating velocities.
        The total key is a diagnostic sum, not an additional reward component.
        """
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError('radius must be finite and positive')
        own = np.asarray(own, dtype=float)
        result = self.encounter_reward.update(own, targets, dt)
        severity = max((r['severity'] for r in result['encounters'] if r['eligible']), default=0.)
        h = float(own[2])
        rotation = np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]])
        velocity = rotation @ own[3:5]
        occupied_count = 0
        for target in targets.values():
            target = np.asarray(target, dtype=float)
            relative_position = target[:2] - own[:2]
            relative_velocity = target[2:] - velocity
            speed_squared = float(relative_velocity @ relative_velocity)
            tcpa = (-float(relative_position @ relative_velocity) / speed_squared
                    if speed_squared > 0 else 0.)
            closest_time = float(np.clip(tcpa, 0., self.config.horizon))
            closest_position = relative_position + closest_time * relative_velocity
            occupied_count += int(np.linalg.norm(closest_position) <= radius)
        direction = -self.config.direction_weight * severity
        vo = -self.config.vo_weight * float(occupied_count > 0)
        info = {'training_colregs_vo_shape_' + k: v for k, v in result.items() if k != 'penalty'}
        info.update({
            'training_colregs_vo_shape_max_severity': float(severity),
            'training_colregs_vo_shape_vo_occupied_count': occupied_count,
            'r_vo_shape_direction': float(direction),
            'r_vo_shape_vo': float(vo),
            'r_vo_shape_total': float(direction + vo),
        })
        return info

