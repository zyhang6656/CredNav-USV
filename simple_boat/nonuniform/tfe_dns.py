"""Arrival-order CTRA-EKF adapter for timestamp-grouped TFE-DNS."""
import numpy as np

from simple_boat.envs.filter_trust import RiskActiveTrust
from simple_boat.envs.tfe_dns import update_discrepancy
from . import ekf


class CTRATrust(RiskActiveTrust):
    def __init__(self, t_min, t_max, risk_distance_threshold, tcpa_horizon):
        self.t_min = t_min
        self.t_max = t_max
        self.risk_distance_threshold = risk_distance_threshold
        self.tcpa_horizon = tcpa_horizon
        self.tracks = {}

    def reset(self):
        self.tracks.clear()

    def update(self, target, step, source_step, dt, previous, covariance,
               posterior_state, sensor_cov, linearization):
        if step == 1:
            # The environment initializes Cartesian observations with 0.10 SD.
            # Preserve its priors for the two unmeasured CTRA components.
            _, initial_tmse = ekf.initialize(ekf.observe(previous), 0.01 * np.eye(4))
            delta, statistics = covariance - initial_tmse, ((0, 0.), (0, 0.))
        else:
            delta, statistics = self.tracks[target]
        f = ekf.transition_jacobian(previous, dt)
        prior_cov, h, gain, innovation = linearization
        delta, statistics = update_discrepancy(
            prior_cov, f @ delta @ f.T, h, gain, sensor_cov, innovation,
            statistics, source_step != step)
        self.tracks[target] = delta, statistics
        cartesian = ekf.observation_jacobian(posterior_state)
        discrepancy = cartesian @ delta @ cartesian.T
        return 1 / (1 + np.linalg.norm(discrepancy, ord=2))
