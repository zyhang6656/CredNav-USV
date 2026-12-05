"""Timestamp-grouped Case-I TFE-DNS for nominal sensor covariance R.

The sufficient statistics belong to one track. Keeping them immutable also
allows the timestamp-replay reference to roll back to an earlier packet.
"""
import numpy as np


def update_discrepancy(prior_cov, prior_delta, measurement_jacobian, gain,
                       sensor_cov, innovation, statistics, delayed):
    """Return posterior FMSE minus estimated TMSE and updated age-group moments."""
    h = measurement_jacobian
    group = int(delayed)
    count, mean = statistics[group]
    projected_tmse = h @ (prior_cov - prior_delta) @ h.T
    excess = innovation**2 - np.diagonal(projected_tmse, axis1=-2, axis2=-1)
    sample = (excess / np.diag(sensor_cov)).mean(axis=-1)
    mean = mean + (sample - mean) / (count + 1)
    groups = list(statistics)
    groups[group] = (count + 1, mean)
    delta_r = (1 - np.maximum(mean, 0))[..., None, None] * sensor_cov
    residual = np.eye(gain.shape[0]) - gain @ h
    delta = residual @ prior_delta @ residual.T + gain @ delta_r @ gain.T
    return delta, tuple(groups)
