"""Six-state CTRA EKF with Cartesian measurements and no truth/control inputs.

State: [x, y, signed speed, course, acceleration, course rate]. Signed speed
keeps the model differentiable through stops; (v, course) and (-v, course+pi)
represent the same Cartesian velocity. No clipping or truth resets are used.

At exactly zero speed, course is locally unobservable. A noiseless restart
perpendicular to the initialized course can therefore trap the first-order
filter at zero speed. The target protocol initializes moving targets and
permanently freezes boundary stops; arbitrary stationary restarts are outside
that protocol. No measurement- or truth-based reset is applied.
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class EKFParameters:
    """Pilot defaults fixed before policy evaluation, not outcome-fitted.

    Continuous white jerk and angular-acceleration spectral densities imply
    about 0.158 m/s^2 and 0.055 rad/s changes per 0.1 s respectively.
    """
    jerk_spectral_density: float = 0.25
    angular_acceleration_spectral_density: float = 0.03
    initial_acceleration_variance: float = 0.5**2
    initial_course_rate_variance: float = 0.3**2
    initial_position_variance: float = 1.0
    initial_velocity_variance: float = 0.25
    low_speed_threshold: float = 0.1

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.low_speed_threshold == 0:
            raise ValueError('low_speed_threshold must be positive')


DEFAULT_PARAMETERS = EKFParameters()
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)


def _state(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError('state must be a finite six-vector')
    return x


def _dt(dt):
    dt = float(dt)
    if not np.isfinite(dt) or dt < 0:
        raise ValueError('dt must be finite and nonnegative')
    return dt


def _covariance(p, size):
    p = np.asarray(p, dtype=float)
    if p.shape != (size, size) or not np.isfinite(p).all():
        raise ValueError(f'covariance must be finite {size} by {size}')
    p = (p + p.T) * .5
    # Singular covariances are valid; tolerate eigensolver roundoff only.
    eigenvalues = np.linalg.eigvalsh(p)
    tolerance = 100 * np.finfo(float).eps * max(1., np.max(np.abs(eigenvalues)))
    if eigenvalues[0] < -tolerance:
        raise ValueError('covariance must be positive semidefinite')
    return p


def _wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def _integrals(x, dt):
    # Bound phase per segment to <= pi for machine-precision quadrature.
    # Unlike closed-form divisions by rate, this is stable at exactly zero.
    segments = max(1, int(np.ceil(abs(x[5]*dt)/np.pi)))
    width = dt / segments
    t = ((np.arange(segments)[:, None] + (_NODES+1)/2)*width).ravel()
    weights = np.tile(_WEIGHTS*width/2, segments)
    phase = x[3] + x[5]*t
    direction = np.column_stack((np.cos(phase), np.sin(phase)))
    perpendicular = np.column_stack((-np.sin(phase), np.cos(phase)))
    speed = x[2] + x[4]*t
    displacement = (weights*speed) @ direction
    dspeed = weights @ direction
    dcourse = (weights*speed) @ perpendicular
    dacceleration = (weights*t) @ direction
    drate = (weights*t*speed) @ perpendicular
    return displacement, dspeed, dcourse, dacceleration, drate


def transition(x, dt):
    x, dt = _state(x), _dt(dt)
    out = x.copy()
    out[:2] += _integrals(x, dt)[0]
    out[2] += x[4]*dt
    out[3] = _wrap(x[3] + x[5]*dt)
    return out


def transition_jacobian(x, dt):
    """Derivative on the local angle chart (wrapping seam excluded)."""
    x, dt = _state(x), _dt(dt)
    _, dv, dc, da, dw = _integrals(x, dt)
    f = np.eye(6)
    f[:2, 2:6] = np.column_stack((dv, dc, da, dw))
    f[2, 4] = dt
    f[3, 5] = dt
    return f


def observe(x):
    x = _state(x)
    return np.array([x[0], x[1], x[2]*np.cos(x[3]), x[2]*np.sin(x[3])])


def observation_jacobian(x):
    x = _state(x)
    c, s = np.cos(x[3]), np.sin(x[3])
    h = np.zeros((4, 6))
    h[0, 0] = h[1, 1] = 1
    h[2, 2], h[2, 3] = c, -x[2]*s
    h[3, 2], h[3, 3] = s, x[2]*c
    return h


def process_noise(x, dt, params=None):
    """Local continuous-white-jerk discretization, PSD by construction.

    Uses midpoint course for the position/speed/acceleration block and an
    integrated angular-acceleration block for course/rate. Turning couplings
    beyond these local blocks are handled by the transition Jacobian.
    """
    x, dt = _state(x), _dt(dt)
    params = params or DEFAULT_PARAMETERS
    course = x[3] + x[5]*dt/2
    lift = np.zeros((6, 3))
    lift[:2, 0] = [np.cos(course), np.sin(course)]
    lift[2, 1] = lift[4, 2] = 1
    block = np.array([[dt**5/20, dt**4/8, dt**3/6],
                      [dt**4/8, dt**3/3, dt**2/2],
                      [dt**3/6, dt**2/2, dt]])
    q = params.jerk_spectral_density * lift @ block @ lift.T
    q[np.ix_([3, 5], [3, 5])] += params.angular_acceleration_spectral_density * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
    return q


def initialize(z, R4=None, params=None):
    params = params or DEFAULT_PARAMETERS
    z = np.asarray(z, dtype=float)
    if z.shape != (4,) or not np.isfinite(z).all():
        raise ValueError('measurement must be a finite four-vector')
    r = np.diag([params.initial_position_variance]*2 + [params.initial_velocity_variance]*2) if R4 is None else _covariance(R4, 4)
    speed = np.linalg.norm(z[2:])
    course = np.arctan2(z[3], z[2]) if speed > 0 else 0.
    x = np.array([z[0], z[1], speed, course, 0., 0.])
    j = np.zeros((6, 4)); j[:2, :2] = np.eye(2)
    c, s = np.cos(course), np.sin(course)
    j[2, 2:] = [c, s]
    if speed >= params.low_speed_threshold:
        j[3, 2:] = np.array([-s, c])/speed
    p = j @ r @ j.T
    if speed < params.low_speed_threshold:
        p[3, 3] = np.pi**2
    p[4, 4] = params.initial_acceleration_variance
    p[5, 5] = params.initial_course_rate_variance
    return x, (p+p.T)/2


def predict(x6, P6, dt, params=None):
    x6, P6 = _state(x6), _covariance(P6, 6)
    f = transition_jacobian(x6, dt)
    p = f @ P6 @ f.T + process_noise(x6, dt, params)
    return transition(x6, dt), (p+p.T)/2


def step(x6, P6, z4, dt, R4, params=None, *, return_linearization=False):
    """One shared predict/update step; R4 is Cartesian sensor covariance."""
    z = np.asarray(z4, dtype=float)
    if z.shape != (4,) or not np.isfinite(z).all():
        raise ValueError('measurement must be a finite four-vector')
    r = _covariance(R4, 4)
    xp, pp = predict(x6, P6, dt, params)
    h = observation_jacobian(xp)
    s = h @ pp @ h.T + r
    try:
        k = np.linalg.solve(s, h @ pp).T
    except np.linalg.LinAlgError:
        k = pp @ h.T @ np.linalg.pinv(s)
    innovation = z-observe(xp)
    x = xp + k @ innovation
    x[3] = _wrap(x[3])
    residual = np.eye(6) - k @ h
    p = residual @ pp @ residual.T + k @ r @ k.T
    posterior = (p+p.T)/2
    if return_linearization:
        return x, posterior, (pp, h, k, innovation)
    return x, posterior


def export_cartesian(x6, P6):
    h = observation_jacobian(x6)
    p = h @ _covariance(P6, 6) @ h.T
    return observe(x6), (p+p.T)/2


def estimator_metadata(params=None):
    return {'name': 'ctra_ekf', 'version': '1.0.0',
            'state': ['x', 'y', 'signed_speed', 'course', 'acceleration', 'course_rate'],
            'measurement': ['x', 'y', 'vx', 'vy'],
            'integration': 'segmented_gauss_legendre_12',
            'process_noise': 'local_continuous_white_jerk_and_angular_acceleration',
            'parameters': asdict(params or DEFAULT_PARAMETERS)}
