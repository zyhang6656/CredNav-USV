"""Seeded, held speed/course references driving the original Otter model.

State samples include t=0. Controls[k] advance states[k] to states[k+1].
Boundary freezing is the explicitly requested nonphysical stop convention.
"""
from dataclasses import dataclass

import numpy as np

from .dynamics import update_usv_full_model


OTTER_PARAMS = {
    'm11': 68.448727294, 'm22': 155.0, 'm33': 41.85,
    'x_u': -77.554432348, 'y_v': -155.0, 'n_r': -41.85,
    'yaw_nonlinear': 10.0, 'k_pos': 0.01108, 'k_neg': 0.006445,
    'y_pontoon': 0.395, 'n_max': 103.930864274, 'n_min': -101.736665504,
    'u_max': 10.0, 'v_max': 5.0, 'r_max': 3.0,
}


@dataclass(frozen=True)
class MotionConfig:
    dt: float = 0.1
    speed_min: float = 0.35
    speed_max: float = 2.5
    speed_increment: float = 0.5
    heading_increment: float = np.pi / 6
    heading_excursion: float = np.pi / 3
    hold_min: float = 2.0
    hold_max: float = 5.0
    boundary_min: float = 1.0
    boundary_max: float = 31.0
    surge_gain: float = 45.0
    heading_gain: float = 35.0
    yaw_gain: float = 45.0

    def __post_init__(self):
        if not all(np.isfinite(v) for v in self.__dict__.values()):
            raise ValueError('motion parameters must be finite')
        if not (self.dt > 0 and 0 < self.speed_min <= self.speed_max
                and self.hold_max >= self.hold_min >= self.dt
                and self.boundary_min < self.boundary_max
                and min(self.speed_increment, self.heading_increment,
                        self.heading_excursion, self.surge_gain,
                        self.heading_gain, self.yaw_gain) >= 0):
            raise ValueError('invalid motion bounds or controller gains')


def sample_commands(initial_state, steps, seed, config=MotionConfig()):
    """Random walk references, held 2–5 s; unrelated to measurement noise."""
    if steps < 2:
        raise ValueError('at least two state samples are required')
    rng = np.random.default_rng(seed)
    initial = np.asarray(initial_state, dtype=float)
    speed = float(np.clip(initial[3], config.speed_min, config.speed_max))
    heading = base_heading = float(initial[2])
    commands = np.empty((steps - 1, 2), dtype=float)
    index = 0
    while index < len(commands):
        # Begin at the source velocity, then perturb after the first hold.
        if index:
            speed = float(np.clip(speed + rng.uniform(-config.speed_increment, config.speed_increment),
                                  config.speed_min, config.speed_max))
            heading = float(np.clip(heading + rng.uniform(-config.heading_increment, config.heading_increment),
                                    base_heading-config.heading_excursion, base_heading+config.heading_excursion))
        length = int(rng.integers(int(np.ceil(config.hold_min/config.dt)),
                                  int(np.floor(config.hold_max/config.dt)) + 1))
        commands[index:index+length] = speed, heading
        index += length
    return commands


def controller(state, desired, config=MotionConfig()):
    """Surge feedforward + speed feedback, heading PD, bounded shaft allocation."""
    _, _, psi, u, _, r = state
    target_u, target_psi = desired
    error = (target_psi - psi + np.pi) % (2*np.pi) - np.pi
    surge = -OTTER_PARAMS['x_u']*target_u + config.surge_gain*(target_u-u)
    yaw = config.heading_gain*error - config.yaw_gain*r
    thrusts = np.array([surge + yaw/OTTER_PARAMS['y_pontoon'],
                       surge - yaw/OTTER_PARAMS['y_pontoon']]) / 2
    coefficients = np.where(thrusts >= 0, OTTER_PARAMS['k_pos'], OTTER_PARAMS['k_neg'])
    shafts = np.sign(thrusts)*np.sqrt(np.abs(thrusts)/coefficients)
    return np.clip(shafts, OTTER_PARAMS['n_min'], OTTER_PARAMS['n_max'])


def simulate_target(initial_state, commands, config=MotionConfig()):
    """Integrate full 3DOF states; permanently freeze on attempted boundary exit."""
    initial = np.asarray(initial_state, dtype=float)
    commands = np.asarray(commands, dtype=float)
    if initial.shape != (6,) or not np.all(np.isfinite(initial)):
        raise ValueError('initial_state must be a finite six-vector')
    if commands.ndim != 2 or commands.shape[1] != 2 or not np.all(np.isfinite(commands)):
        raise ValueError('commands must be finite [speed,heading] pairs')
    if np.any(initial[:2] < config.boundary_min) or np.any(initial[:2] > config.boundary_max):
        raise ValueError('initial target must be inside the boundary')
    states = np.empty((len(commands)+1, 6))
    states[0] = initial
    controls = np.zeros((len(commands), 2))
    stop_index = -1
    for k, desired in enumerate(commands):
        controls[k] = controller(states[k], desired, config)
        nxt = update_usv_full_model(states[k], *controls[k], config.dt, OTTER_PARAMS)
        if np.any(nxt[:2] < config.boundary_min) or np.any(nxt[:2] > config.boundary_max):
            stop_index = k+1
            states[k+1:] = states[k]
            states[k+1:, 3:] = 0
            break
        states[k+1] = nxt
    c, s = np.cos(states[:,2]), np.sin(states[:,2])
    truth = np.column_stack([states[:,:2], states[:,3]*c-states[:,4]*s,
                            states[:,3]*s+states[:,4]*c])
    return {'states': states, 'controls': controls, 'truth': truth, 'stop_index': stop_index}
