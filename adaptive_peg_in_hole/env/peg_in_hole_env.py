"""MuJoCo Panda peg environment, using the official Menagerie model.

Frame convention: world is right-handed with +Z up and the default hole's
insertion direction is world -Z. A configured hole.rotation maps its +Z
(insertion) task frame into world. Pose and twist refer to site ``peg_mount``; the peg
projects along that site's local +Z, normally down. ``rotation`` maps site
coordinates to world coordinates. ``velocity`` is [linear, angular] in world
coordinates, evaluated at the mount. ``tip_position`` is the world position of
site ``peg_tip``. ``wrench`` is [force, torque] in world coordinates, exerted
on the peg by non-robot geoms, with torque about the mount. In particular,
downward insertion normally produces a positive-Z reaction force. Sensor noise
and per-reset bias are disabled by default; configure them under env.sensor.

Important names: joint1..joint7, actuator1..actuator7, peg_mount, peg_tip,
hole_surface, hole_bottom, peg_shaft, peg_chamfer, hole_wall_00..31, hole_stop.
``model`` and ``data`` are public MuJoCo objects; joint and actuator indices,
site IDs, and ``hole_position`` / ``hole_bottom_position`` are also exposed.
This class does not implement a controller, ROI, or success/timeout policy.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import mujoco
import numpy as np

try:
    from ..assets.generate_scene import ACTUATOR_NAMES, JOINT_NAMES, PEG_GEOM_NAMES, scene_xml
except ImportError:
    from assets.generate_scene import ACTUATOR_NAMES, JOINT_NAMES, PEG_GEOM_NAMES, scene_xml


def _section(config: dict, *path: str) -> dict:
    value = config
    for key in path:
        if not isinstance(value, dict):
            return {}
        value = value.get(key, {})
    return value if isinstance(value, dict) else {}


def _lookup(config: dict, key: str, default: Any, *paths: tuple[str, ...]) -> Any:
    for path in paths:
        section = _section(config, *path)
        if key in section:
            return section[key]
    return config.get(key, default)


def _six(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(6, arr.item())
    if arr.shape != (6,) or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be a nonnegative scalar or six-vector")
    return arr


class PegInHoleEnv:
    """Torque-driven 1 kHz environment; ``step`` returns the new observation.

    Config accepts flat keys or nested ``env``, ``env.sensor``, ``scene.peg``,
    ``scene.hole``, and ``physics`` sections (see the scene generator). Sensor
    keys: ``noise_std`` and ``bias_std`` (scalar or six-vector, SI units).
    Reset samples bias once; noise is sampled once per step, not per observe.
    ``friction_range`` optionally specifies a uniform [min,max] sliding friction
    for peg and hole each reset. Alternatively scene.friction_randomization is
    a fractional +/- variation about the configured sliding friction.
    ``control_dt`` defaults to 0.001 s and must be
    an integer multiple of physics timestep; repeated physics substeps hold the
    same torque. ``initial_q`` optionally supplies the seven arm joint angles.
    """

    JOINT_NAMES = JOINT_NAMES
    ACTUATOR_NAMES = ACTUATOR_NAMES
    PEG_GEOM_NAMES = PEG_GEOM_NAMES
    TORQUE_LIMITS = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)
    DEFAULT_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853], dtype=float)

    def __init__(self, config: dict, seed: int = 0):
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary")
        self.config = copy.deepcopy(config)
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.config))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.joint_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES])
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_indices = self.model.jnt_dofadr[self.joint_ids].copy()
        self.actuator_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES])
        self.mount_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "peg_mount")
        self.tip_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "peg_tip")
        self.hole_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "hole_surface")
        self.hole_bottom_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "hole_bottom")
        self.peg_geom_ids = frozenset(self._id(mujoco.mjtObj.mjOBJ_GEOM, n) for n in PEG_GEOM_NAMES)
        self.hole_geom_ids = np.array([i for i in range(self.model.ngeom) if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("hole_")], dtype=int)
        self._robot_body_ids = self._descendants(self._id(mujoco.mjtObj.mjOBJ_BODY, "link0"))
        self._contact_geom_ids = np.array(sorted(self.peg_geom_ids | set(self.hole_geom_ids)), dtype=int)
        self._base_friction = self.model.geom_friction.copy()
        sensor_paths = (("env", "sensor"), ("sensor",), ("env",))
        self.noise_std = _six(_lookup(config, "noise_std", _lookup(config, "sensor_noise_std", 0.0, ("scene",)), *sensor_paths), "noise_std")
        self.bias_std = _six(_lookup(config, "bias_std", _lookup(config, "sensor_bias_std", 0.0, ("scene",)), *sensor_paths), "bias_std")
        self.friction_range = _lookup(config, "friction_range", None, ("env",), ("physics",), ("scene", "physics"))
        randomization = float(_lookup(config, "friction_randomization", 0.0, ("env",), ("scene",), ("physics",)))
        if not math.isfinite(randomization) or not 0 <= randomization <= 1:
            raise ValueError("friction_randomization must be a fraction in [0,1]")
        if self.friction_range is None and randomization:
            base = float(self.model.geom_friction[next(iter(self.peg_geom_ids)), 0])
            self.friction_range = [base * (1 - randomization), base * (1 + randomization)]
        if self.friction_range is not None:
            f = np.asarray(self.friction_range, dtype=float)
            if f.shape != (2,) or not np.all(np.isfinite(f)) or f[0] < 0 or f[1] < f[0]:
                raise ValueError("friction_range must be [nonnegative min, max]")
            self.friction_range = f
        self.control_dt = float(_lookup(config, "control_dt", 0.001, ("env",), ("physics",)))
        ratio = self.control_dt / self.model.opt.timestep
        if not math.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), rtol=0, atol=1e-8):
            raise ValueError("control_dt must be a positive integer multiple of physics timestep")
        self.substeps = round(ratio)
        self.initial_q = np.asarray(_lookup(config, "initial_q", self.DEFAULT_Q, ("env",), ("robot",)), dtype=float).copy()
        if self.initial_q.shape != (7,) or not np.all(np.isfinite(self.initial_q)):
            raise ValueError("initial_q must be a finite seven-vector")
        ranges = self.model.jnt_range[self.joint_ids]
        if np.any(self.initial_q < ranges[:, 0]) or np.any(self.initial_q > ranges[:, 1]):
            raise ValueError("initial_q exceeds Panda joint limits")
        self._sensor_bias = np.zeros(6)
        self._sensor_noise = np.zeros(6)
        self.reset()

    def _id(self, kind, name):
        value = mujoco.mj_name2id(self.model, kind, name)
        if value < 0:
            raise ValueError(f"Model is missing {name}")
        return value

    def _descendants(self, body_id):
        result = {int(body_id)}
        for i in range(body_id + 1, self.model.nbody):
            if int(self.model.body_parentid[i]) in result:
                result.add(i)
        return result

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.model.geom_friction[:] = self._base_friction
        if self.friction_range is not None:
            self.model.geom_friction[self._contact_geom_ids, 0] = self.rng.uniform(*self.friction_range)
        self._sensor_bias = self.rng.normal(size=6) * self.bias_std
        self._sensor_noise = self.rng.normal(size=6) * self.noise_std
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_indices] = self.initial_q
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    @property
    def hole_position(self):
        return self.data.site_xpos[self.hole_site_id].copy()

    @property
    def hole_bottom_position(self):
        return self.data.site_xpos[self.hole_bottom_site_id].copy()

    def _contact_wrench(self):
        wrench = np.zeros(6)
        origin = self.data.site_xpos[self.mount_site_id]
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self.peg_geom_ids) == (g2 in self.peg_geom_ids):
                continue
            other = g2 if g1 in self.peg_geom_ids else g1
            if int(self.model.geom_bodyid[other]) in self._robot_body_ids:
                continue
            contact_wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, contact_wrench)
            # mj_contactForce gives the wrench on geom2; rows of frame map
            # world vectors into the contact frame.
            sign = 1.0 if g2 in self.peg_geom_ids else -1.0
            frame = np.asarray(contact.frame).reshape(3, 3)
            force = sign * (frame.T @ contact_wrench[:3])
            torque = sign * (frame.T @ contact_wrench[3:])
            wrench[:3] += force
            wrench[3:] += torque + np.cross(contact.pos - origin, force)
        return wrench

    def observe(self) -> dict:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.mount_site_id)
        return {
            "position": self.data.site_xpos[self.mount_site_id].copy(),
            "rotation": self.data.site_xmat[self.mount_site_id].reshape(3, 3).copy(),
            "velocity": np.concatenate((jacp @ self.data.qvel, jacr @ self.data.qvel)),
            "q": self.data.qpos[self.qpos_indices].copy(),
            "dq": self.data.qvel[self.dof_indices].copy(),
            "wrench": self._contact_wrench() + self._sensor_bias + self._sensor_noise,
            "time": float(self.data.time),
            "tip_position": self.data.site_xpos[self.tip_site_id].copy(),
        }

    def step(self, torque) -> dict:
        torque = np.asarray(torque, dtype=float)
        if torque.shape != (7,) or not np.all(np.isfinite(torque)):
            raise ValueError("torque must be a finite seven-vector")
        self.data.ctrl[self.actuator_ids] = np.clip(torque, -self.TORQUE_LIMITS, self.TORQUE_LIMITS)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        # Synchronize Cartesian quantities and constraint forces with final qpos.
        mujoco.mj_forward(self.model, self.data)
        self._sensor_noise = self.rng.normal(size=6) * self.noise_std
        return self.observe()

    def close(self):
        """No renderer or external resources are owned by this environment."""