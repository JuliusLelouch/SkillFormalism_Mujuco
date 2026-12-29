"""Five-node peg-in-hole manipulation primitive.

Observations and controller targets are world-frame quantities. The hole frame
has origin at the hole surface, +z pointing *into* the hole, and +x in the
direction of the fit motion. ``hole_rotation`` maps hole vectors into world.
``wrench`` is the external wrench ON the robot at the observed task point, in
world coordinates, ordered [force, torque]. Thus resisting contact forces are
negative on the commanded +z/+x axes. All distances are metres, angles radians,
and oscillation frequencies Hz. See ``PegInHoleFSM`` for configuration.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..control.trajectory import (TrapezoidalPoseTrajectory, _vector,
                                  rotation_error, rotation_matrix,
                                  rotvec_spatial_velocity, sinusoidal_oscillation)


class PegInHoleFSM:
    """Approach, contact, fit, align, insert; expose terminal status and cost.

    Configuration is either a skill section directly or a dict with a
    ``skill`` section. Supply ``hole_position`` (surface centre, world), or
    ``hole: {position: ...}`` at the top level. The scene section's hole
    position and depth are also supported. ``hole_rotation`` (or
    ``hole.rotation``) defaults to diag(1,-1,-1), i.e. insertion down world z.
    ``tool_rotation`` is the desired world tool orientation at alignment and
    defaults to hole_rotation; set it explicitly if the site's axes differ.
    ``approach_position`` is a world-frame *site* position; by default it is
    hole_position + hole_rotation @ [-0.015, 0, -0.07]. It must be chosen for
    the actual peg length, rim and robot configuration. ``phi_init`` tilts the
    tool about the hole y axis.

    Other settings: f_c=10 N (alias ``fc``), s=0.2, velocity_max=[.1,.1,.1,1,1,1],
    acceleration_max=[.2,.2,.2,2,2,2], a_t=.001 m, a_r=.01 rad,
    omega_t=1 Hz, omega_r=1 Hz, phi_xy=0, phi_rotation=0, hole_depth=.035 m,
    depth_tolerance=.0015 m, lateral_tolerance=.001 m, tilt_tolerance=2 deg,
    t_max=15 s, tau_max=10 Nm, w_dist=1, and force_blend_time=.02 s.
    ``roi_min``/``roi_max`` bound observed site position in the hole frame;
    default [-.3,-.3,-.5] to [.3,.3,.1]. Contact signs can be inverted via
    ``contact_sign_z``/``contact_sign_x`` (default -1). Contact thresholding
    uses signed forces, not absolute values. ``contact_debounce`` specifies the
    required continuous threshold duration (default 0). ``reset`` and ``update``
    return controller targets with world-frame position, rotation, velocity and
    wrench. ``status`` is 'running', 'success', or 'failure'; terminal updates
    hold the current pose with zero commanded wrench and velocity. ``node`` is
    'n1'...'n5'; ``failure_reason`` is None or a short string. ``cost`` is None
    while running, insertion time on success, or t_max + w_dist times the
    Euclidean tip-to-bottom-centre distance on failure.

    Oscillation amplitudes may be reduced to satisfy conservative world-frame
    velocity bounds. Nonzero phase shifts the oscillation centre so its initial
    offset is zero; excursions relative to the entry pose can reach twice the
    configured amplitude. The default approach and ROI are examples, not
    collision-checked paths or substitutes for task-specific safety limits.
    """

    def __init__(self, config):
        cfg = dict(config.get("skill", config))
        scene = config.get("scene", {})
        hole = config.get("hole", scene.get("hole", {}))
        hole_position = cfg.get("hole_position", hole.get("position", scene.get("hole_position")))
        if hole_position is None and "scene" in config:
            # Match the scene generator's documented default hole centre.
            hole_position = [0.5, 0., 0.2]
        if hole_position is None:
            raise ValueError("configure hole_position at the hole surface centre")
        self.hole_position = _vector(hole_position, 3, "hole_position").copy()
        self.hole_rotation = rotation_matrix(cfg.get("hole_rotation", hole.get("rotation",
                                                np.diag([1., -1., -1.]))), "hole_rotation").copy()
        self.tool_rotation = rotation_matrix(cfg.get("tool_rotation", self.hole_rotation),
                                             "tool_rotation").copy()
        self.approach_position = _vector(cfg.get("approach_position", self.hole_position +
                                                self.hole_rotation @ np.array([-.015, 0., -.07])),
                                         3, "approach_position").copy()
        controller = config.get("controller", {})
        trial = config.get("trial", {})
        self.velocity_max = _vector(cfg.get("velocity_max", controller.get("velocity_max", [.1]*3 + [1.]*3)), 6, "velocity_max")
        self.acceleration_max = _vector(cfg.get("acceleration_max", [.2]*3 + [2.]*3), 6, "acceleration_max")
        self.roi_min = _vector(cfg.get("roi_min", [-.3, -.3, -.5]), 3, "roi_min")
        self.roi_max = _vector(cfg.get("roi_max", [.3, .3, .1]), 3, "roi_max")
        self.tau_max = _vector(cfg.get("tau_max", 10.), 3, "tau_max")
        defaults = {"f_c": cfg.get("fc", 10.), "s": .2, "phi_init": .1, "a_t": .001, "a_r": .01,
                    "omega_t": 1., "omega_r": 1., "phi_xy": 0., "phi_rotation": 0.,
                    "hole_depth": hole.get("depth", scene.get("hole_depth", .035)), "depth_tolerance": .0015, "lateral_tolerance": .001,
                    "tilt_tolerance": np.deg2rad(2.), "t_max": trial.get("t_max", 15.), "w_dist": trial.get("w_dist", 1.),
                    "force_blend_time": .02, "contact_debounce": 0.,
                    "position_tolerance": .001, "orientation_tolerance": np.deg2rad(2.),
                    "contact_sign_z": -1., "contact_sign_x": -1.}
        for key, default in defaults.items():
            value = float(cfg.get(key, default))
            if not np.isfinite(value):
                raise ValueError(f"{key} must be finite")
            setattr(self, key, value)
        if (np.any(self.velocity_max <= 0) or np.any(self.acceleration_max <= 0)
                or np.any(self.roi_min >= self.roi_max) or np.any(self.tau_max <= 0)
                or self.f_c <= 0 or not 0 <= self.s <= 1 or self.t_max <= 0
                or self.hole_depth <= 0 or self.depth_tolerance < 0
                or self.lateral_tolerance < 0 or self.tilt_tolerance < 0
                or self.position_tolerance <= 0 or self.orientation_tolerance <= 0
                or min(self.a_t, self.a_r, self.omega_t, self.omega_r, self.w_dist,
                       self.force_blend_time, self.contact_debounce) < 0
                or abs(self.contact_sign_x) != 1 or abs(self.contact_sign_z) != 1):
            raise ValueError("invalid skill limits or parameters")
        # Bound oscillatory velocity conservatively in every world component.
        linear_budget = max(0., np.min(self.velocity_max[:3]) * (1 - self.s))
        angular_budget = np.min(self.velocity_max[3:])
        self._a_t = min(self.a_t, linear_budget / (np.sqrt(2) * 2 * np.pi * self.omega_t)) if self.omega_t else self.a_t
        self._a_r = min(self.a_r, angular_budget / (np.sqrt(2) * 2 * np.pi * self.omega_r)) if self.omega_r else self.a_r
        self.node = None
        self._status = "uninitialized"
        self.failure_reason = None
        self.cost = None
        self.contact_time = self._end_time = None
        self.elapsed_time = 0.
        self.max_force = 0.

    @property
    def status(self):
        return self._status

    @property
    def insertion_time(self):
        if self.contact_time is None:
            return None
        return (self._end_time if self._end_time is not None else self.elapsed_time) - self.contact_time

    def _read_obs(self, obs):
        return (_vector(obs["position"], 3, "obs.position"),
                rotation_matrix(obs["rotation"], "obs.rotation"),
                _vector(obs["wrench"], 6, "obs.wrench"),
                _vector(obs["tip_position"], 3, "obs.tip_position"))

    def _trajectory(self, position, rotation, goal_position, goal_rotation):
        return TrapezoidalPoseTrajectory(position, rotation, goal_position, goal_rotation,
                                         self.velocity_max, self.acceleration_max)

    def reset(self, obs):
        position, rotation, _, _ = self._read_obs(obs)
        self._status, self.node, self.failure_reason = "running", "n1", None
        self.elapsed_time = self.node_time = 0.
        self.contact_time = self._end_time = None
        self.cost = None
        self.max_force = 0.
        self._contact_duration = 0.
        self._position, self._rotation = position.copy(), rotation.copy()
        tilt = self.hole_rotation @ Rotation.from_rotvec([0., self.phi_init, 0.]).as_matrix() @ self.hole_rotation.T
        self._motion = self._trajectory(position, rotation, self.approach_position, tilt @ self.tool_rotation)
        return self._target(position, rotation, np.zeros(6), np.zeros(6))

    @staticmethod
    def _target(position, rotation, velocity, wrench):
        return {"position": np.asarray(position).copy(), "rotation": np.asarray(rotation).copy(),
                "velocity": np.asarray(velocity).copy(), "wrench": np.asarray(wrench).copy()}

    def _enter(self, node, position, rotation):
        self.node, self.node_time, self._contact_duration = node, 0., 0.
        self._position, self._rotation = position.copy(), rotation.copy()
        if node == "n4":
            self._motion = self._trajectory(position, rotation, position, self.tool_rotation)

    def _terminal(self, status, reason, position, rotation, tip):
        self._status, self.failure_reason, self._end_time = status, reason, self.elapsed_time
        goal = self.hole_position + self.hole_rotation @ np.array([0., 0., self.hole_depth])
        self.cost = (self.insertion_time if status == "success" else
                     self.t_max + self.w_dist * np.linalg.norm(goal - tip))
        return self._target(position, rotation, np.zeros(6), np.zeros(6))

    def update(self, obs, dt):
        if self._status == "uninitialized":
            raise RuntimeError("call reset(obs) before update")
        position, rotation, wrench, tip = self._read_obs(obs)
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if self._status != "running":
            return self._target(position, rotation, np.zeros(6), np.zeros(6))
        self.elapsed_time += dt
        self.node_time += dt
        self.max_force = max(self.max_force, float(np.linalg.norm(wrench[:3])))
        relative = self.hole_rotation.T @ (position - self.hole_position)
        if np.any(relative < self.roi_min) or np.any(relative > self.roi_max):
            return self._terminal("failure", "roi", position, rotation, tip)
        if np.any(np.abs(wrench[3:]) > self.tau_max):
            return self._terminal("failure", "torque_limit", position, rotation, tip)
        if self.elapsed_time >= self.t_max:
            return self._terminal("failure", "timeout", position, rotation, tip)
        force = self.hole_rotation.T @ wrench[:3]
        if self.node == "n1":
            p, r, v, done = self._motion.sample(self.node_time)
            if (done and np.linalg.norm(p - position) <= self.position_tolerance
                    and np.linalg.norm(rotation_error(r, rotation)) <= self.orientation_tolerance):
                self._enter("n2", position, rotation)
            else:
                return self._target(p, r, v, np.zeros(6))
        elif self.node in ("n2", "n3"):
            detected = (self.contact_sign_z * force[2] >= self.f_c if self.node == "n2"
                        else self.contact_sign_x * force[0] >= self.f_c)
            self._contact_duration = self._contact_duration + dt if detected else 0.
            if detected and self._contact_duration >= self.contact_debounce:
                if self.node == "n2":
                    self.contact_time = self.elapsed_time
                    self._enter("n3", position, rotation)
                else:
                    self._enter("n4", position, rotation)
            else:
                direction = np.array([0., 0., 1.]) if self.node == "n2" else np.array([1., 0., 0.])
                speed = self.s * np.min(self.velocity_max[:3])
                self._position += self.hole_rotation @ direction * speed * dt
                feed = np.zeros(6)
                if self.node == "n3":
                    blend = 1. if self.force_blend_time == 0 else min(1., self.node_time / self.force_blend_time)
                    feed[:3] = self.hole_rotation @ np.array([0., 0., self.f_c * blend])
                return self._target(self._position, self._rotation,
                                    np.r_[self.hole_rotation @ direction * speed, np.zeros(3)], feed)
        elif self.node == "n4":
            p, r, v, done = self._motion.sample(self.node_time)
            if done and np.linalg.norm(rotation_error(r, rotation)) <= self.orientation_tolerance:
                self._enter("n5", position, rotation)
            else:
                blend = 1. if self.force_blend_time == 0 else min(1., self.node_time / self.force_blend_time)
                return self._target(p, r, v, np.r_[self.hole_rotation @ np.array([self.f_c, 0., self.f_c]) * blend, np.zeros(3)])
        else:
            tip_h = self.hole_rotation.T @ (tip - self.hole_position)
            axis = rotation @ self.tool_rotation.T @ self.hole_rotation[:, 2]
            tilt = np.arccos(np.clip(axis @ self.hole_rotation[:, 2], -1., 1.))
            if (abs(tip_h[2] - self.hole_depth) <= self.depth_tolerance
                    and np.linalg.norm(tip_h[:2]) <= self.lateral_tolerance and tilt <= self.tilt_tolerance):
                return self._terminal("success", None, position, rotation, tip)
            offsets, rates = sinusoidal_oscillation(self.node_time, self._a_t, self._a_r,
                                                    self.omega_t, self.omega_r,
                                                    self.phi_xy, self.phi_rotation)
            speed = self.s * np.min(self.velocity_max[:3])
            p = self._position + self.hole_rotation @ (offsets[:3] + np.array([0., 0., speed * self.node_time]))
            rotvec = self.hole_rotation @ offsets[3:]
            r = Rotation.from_rotvec(rotvec).as_matrix() @ self._rotation
            angular = rotvec_spatial_velocity(rotvec, self.hole_rotation @ rates[3:])
            v = np.r_[self.hole_rotation @ (rates[:3] + np.array([0., 0., speed])), angular]
            return self._target(p, r, v, np.zeros(6))
        # Every transition starts at the measured pose, with no commanded jump.
        return self._target(position, rotation, np.zeros(6), np.zeros(6))