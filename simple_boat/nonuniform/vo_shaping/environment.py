"""Training adapter preserving the frozen environment and cache protocol."""
import math

from simple_boat.nonuniform.training.environment import USVEnvTraining
from .reward import VOShapeReward


class USVEnvVOShape(USVEnvTraining):
    def __init__(self, *args, vo_shaping_config=None, colregs_reward_weight=0., **kwargs):
        if not math.isfinite(colregs_reward_weight) or colregs_reward_weight != 0:
            raise ValueError('VO shaping requires colregs_reward_weight=0')
        # Base construction may dispatch reset; create the independent engine first.
        self.vo_shape_reward = VOShapeReward(vo_shaping_config)
        super().__init__(*args, colregs_reward_weight=0., **kwargs)

    def reset(self, *args, **kwargs):
        self.vo_shape_reward.reset()
        return super().reset(*args, **kwargs)

    def step(self, action):
        obs, base_reward, terminated, truncated, info = super().step(action)
        # This helper transforms only current body-frame EKF estimates. Truth
        # remains available exclusively to the inherited optional audit engine.
        shaped = self.vo_shape_reward.update(
            self.ship_state[:5], self._estimated_world_targets(), self.dt,
            self.R_usv + self.dyn_radius,
        )
        info.update(shaped)
        return obs, float(base_reward + shaped['r_vo_shape_total']), terminated, truncated, info
