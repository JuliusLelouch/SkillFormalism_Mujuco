"""World-frame pose trajectories used by the peg-in-hole skill.

Rotations map tool coordinates into world coordinates. Angular velocities are
spatial/world-frame vectors. Frequencies of oscillations are in Hz, not rad/s.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(value, size, name):
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        value = np.full(size, value.item())
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite scalar or {size}-vector")
    return value


def rotation_matrix(value, name="rotation"):
    value = np.asarray(value, dtype=float)
    if (value.shape != (3, 3) or not np.all(np.isfinite(value))
            or not np.allclose(value.T @ value, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(value), 1.0, atol=1e-5)):
        raise ValueError(f"{name} must be a proper 3x3 rotation matrix")
    return value


def rotation_error(desired, current):
    """Shortest world-frame rotation vector taking current to desired."""
    return Rotation.from_matrix(rotation_matrix(desired) @ rotation_matrix(current).T).as_rotvec()


class TrapezoidalPoseTrajectory:
    """Synchronized straight-line translation and shortest-path SO(3) motion.

    ``velocity_limit`` and ``acceleration_limit`` are scalars or six-vectors,
    in m/s and rad/s, and m/s² and rad/s² respectively. ``sample`` returns
    ``(position, rotation, spatial_velocity, finished)``.
    """

    def __init__(self, start_position, start_rotation, end_position, end_rotation,
                 velocity_limit, acceleration_limit):
        self.start = _vector(start_position, 3, "start_position")
        self.start_rotation = rotation_matrix(start_rotation).copy()
        self.delta = _vector(end_position, 3, "end_position") - self.start
        self.rotvec = rotation_error(end_rotation, self.start_rotation)
        displacement = np.r_[self.delta, self.rotvec]
        v = _vector(velocity_limit, 6, "velocity_limit")
        a = _vector(acceleration_limit, 6, "acceleration_limit")
        if np.any(v <= 0) or np.any(a <= 0):
            raise ValueError("trajectory limits must be strictly positive")
        active = np.abs(displacement) > 1e-12
        if not np.any(active):
            self.accel_time = self.cruise_time = self.duration = self.accel = 0.0
            return
        vmax = np.min(v[active] / np.abs(displacement[active]))
        amax = np.min(a[active] / np.abs(displacement[active]))
        self.accel_time = min(vmax / amax, np.sqrt(1.0 / amax))
        self.accel = amax
        self.cruise_time = max(0.0, (1.0 - amax * self.accel_time**2)
                               / (amax * self.accel_time))
        self.duration = 2 * self.accel_time + self.cruise_time

    def sample(self, time):
        t = float(time)
        if not np.isfinite(t):
            raise ValueError("time must be finite")
        t = max(0.0, t)
        ta, tc, a = self.accel_time, self.cruise_time, self.accel
        if t >= self.duration:
            progress, speed, finished = 1.0, 0.0, True
        elif t < ta:
            progress, speed, finished = 0.5 * a * t**2, a * t, False
        elif t < ta + tc:
            progress = 0.5 * a * ta**2 + a * ta * (t - ta)
            speed, finished = a * ta, False
        else:
            remaining = self.duration - t
            progress, speed, finished = 1.0 - 0.5 * a * remaining**2, a * remaining, False
        position = self.start + progress * self.delta
        rotation = Rotation.from_rotvec(progress * self.rotvec).as_matrix() @ self.start_rotation
        return position, rotation, speed * np.r_[self.delta, self.rotvec], finished


def sinusoidal_oscillation(time, translation_amplitude, rotation_amplitude,
                           translation_frequency, rotation_frequency,
                           phase_xy=0.0, phase_rotation=0.0):
    """Return hole-frame offset and derivative as 6-vectors.

    Oscillations start at zero offset, including for nonzero phase. The
    rotational components are exponential coordinates; use
    ``rotvec_spatial_velocity`` to convert their derivative to angular velocity.
    """
    t = float(time)
    values = np.asarray([t, translation_amplitude, rotation_amplitude,
                         translation_frequency, rotation_frequency,
                         phase_xy, phase_rotation], dtype=float)
    if not np.all(np.isfinite(values)) or t < 0 or np.any(values[1:5] < 0):
        raise ValueError("time, amplitudes and frequencies must be finite and nonnegative")
    phases = np.array([0.0, phase_xy, 0.0, phase_rotation])
    frequencies = 2 * np.pi * np.array([translation_frequency] * 2 + [rotation_frequency] * 2)
    amplitudes = np.array([translation_amplitude] * 2 + [rotation_amplitude] * 2)
    angle = frequencies * t + phases
    offsets = amplitudes * (np.sin(angle) - np.sin(phases))
    rates = amplitudes * frequencies * np.cos(angle)
    return (np.array([offsets[0], offsets[1], 0, offsets[2], offsets[3], 0]),
            np.array([rates[0], rates[1], 0, rates[2], rates[3], 0]))


def rotvec_spatial_velocity(rotvec, derivative):
    """World/spatial angular velocity for R(t) = exp([rotvec(t)]x)."""
    r = _vector(rotvec, 3, "rotvec")
    dr = _vector(derivative, 3, "derivative")
    theta = np.linalg.norm(r)
    if theta < 1e-7:
        return dr + 0.5 * np.cross(r, dr) + np.cross(r, np.cross(r, dr)) / 6
    return (dr + (1 - np.cos(theta)) / theta**2 * np.cross(r, dr)
            + (theta - np.sin(theta)) / theta**3 * np.cross(r, np.cross(r, dr)))