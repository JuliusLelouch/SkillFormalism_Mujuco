"""Adaptive Cartesian impedance control for a seven-joint torque-driven arm.

All target/observation poses, twists and wrenches are in the MuJoCo world
frame, with twist/wrench ordered linear then angular. ``position`` and
``velocity`` must refer to the configured site, not a different tool point.
See ``AdaptiveImpedanceController`` for configuration and reset semantics.
"""

from __future__ import annotations

import numpy as np

from .trajectory import rotation_error, rotation_matrix, _vector


def _six(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape == (2,):
        value = np.repeat(value, 3)
    return _vector(value, 6, name)


class AdaptiveImpedanceController:
    """Compute seven arm joint torques from a world-frame Cartesian target.

    ``config`` can contain a ``controller`` section or be the section itself.
    Integration setting: ``site_name`` (default ``peg_mount``)
    identifies the site measured by obs. ``joint_names`` defaults to Panda
    ``joint1`` ... ``joint7``; alternatively supply seven ``dof_indices``.
    The selected joints must be independent one-DoF torque-actuated arm joints.

    Target keys: ``position`` (3), ``rotation`` (3x3), ``velocity`` (6), and
    ``wrench`` (6, optional, commanded wrench on the robot). All are in world
    coordinates. Parameters alpha, beta, gamma_alpha, gamma_beta, K_min, K_max,
    K_initial, F_ff_max, velocity_max, and zeta accept a scalar, a two-vector
    [translation, rotation], or a six-vector. The adaptation reference period
    is ``adaptation_period`` (default 0.001 s); integration uses ``dt`` (default
    model timestep). Call ``reset()`` after every environment reset. Limits are
    always applied, including on the first step; the default rate limit starts
    from zero torque. No collision or emergency-stop safety is implied.
    """

    def __init__(self, env, config):
        try:
            import mujoco
        except ImportError as exc:
            raise ImportError("AdaptiveImpedanceController requires mujoco") from exc
        self.mj = mujoco
        self.env, self.model, self.data = env, env.model, env.data
        cfg = config.get("controller", config)
        self.cfg = dict(cfg)
        site_name = cfg.get("site_name", "peg_mount")
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"MuJoCo site {site_name!r} not found; configure site_name")
        if "dof_indices" in cfg:
            indices = np.asarray(cfg["dof_indices"])
            if indices.shape != (7,) or not np.all(indices == indices.astype(int)):
                raise ValueError("dof_indices must contain seven integer indices")
            self.dofs = indices.astype(int)
        else:
            names = cfg.get("joint_names", [f"joint{i}" for i in range(1, 8)])
            if len(names) != 7:
                raise ValueError("joint_names must contain seven joint names")
            self.dofs = []
            for name in names:
                joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                if joint < 0:
                    raise ValueError(f"MuJoCo joint {name!r} not found")
                if self.model.jnt_type[joint] not in (mujoco.mjtJoint.mjJNT_HINGE,
                                                       mujoco.mjtJoint.mjJNT_SLIDE):
                    raise ValueError(f"joint {name!r} must have one DoF")
                self.dofs.append(self.model.jnt_dofadr[joint])
            self.dofs = np.asarray(self.dofs, dtype=int)
        if (len(set(self.dofs)) != 7 or np.any(self.dofs < 0)
                or np.any(self.dofs >= self.model.nv)):
            raise ValueError("dof_indices must be distinct and within model.nv")

        self.dt = float(cfg.get("dt", getattr(env, "control_dt", self.model.opt.timestep)))
        self.adaptation_period = float(cfg.get("adaptation_period", 0.001))
        self.kappa = float(cfg.get("kappa", 0.05))
        self.regularization = float(cfg.get("jacobian_regularization", 0.02))
        if not np.all(np.isfinite([self.dt, self.adaptation_period, self.kappa, self.regularization])) or (
                self.dt <= 0 or self.adaptation_period <= 0 or self.kappa < 0 or self.regularization <= 0):
            raise ValueError("dt, adaptation_period and regularization must be positive; kappa nonnegative")
        self.alpha = _six(cfg.get("alpha", 0.0), "alpha")
        self.beta = _six(cfg.get("beta", 0.0), "beta")
        self.gamma_alpha = _six(cfg.get("gamma_alpha", 0.0), "gamma_alpha")
        self.gamma_beta = _six(cfg.get("gamma_beta", 0.0), "gamma_beta")
        self.k_min = _six(cfg.get("K_min", 0.0), "K_min")
        self.k_max = _six(cfg.get("K_max", [2000]*3 + [200]*3), "K_max")
        self.k_initial = _six(cfg.get("K_initial", [400]*3 + [30]*3), "K_initial")
        self.ff_max = _six(cfg.get("F_ff_max", [10]*3 + [5]*3), "F_ff_max")
        self.velocity_max = _six(cfg.get("velocity_max", [0.1]*3 + [1.0]*3), "velocity_max")
        self.zeta = _six(cfg.get("zeta", 1.0), "zeta")
        self.mass_max = _six(cfg.get("effective_mass_max", [100]*3 + [20]*3), "effective_mass_max")
        self.torque_max = _vector(cfg.get("torque_max", [87]*4 + [12]*3), 7, "torque_max")
        self.torque_rate_max = _vector(cfg.get("torque_rate_max", 1000.0), 7, "torque_rate_max")
        self.k_null = _vector(cfg.get("K_null", 10.0), 7, "K_null")
        self.d_null = _vector(cfg.get("D_null", 2.0), 7, "D_null")
        self.q_home_config = None if cfg.get("q_home") is None else _vector(cfg["q_home"], 7, "q_home")
        for name in ("alpha", "beta", "gamma_alpha", "gamma_beta", "k_min", "ff_max",
                     "zeta", "k_null", "d_null"):
            if np.any(getattr(self, name) < 0):
                raise ValueError(f"{name} must be nonnegative")
        if (np.any(self.k_max < self.k_min) or np.any(self.velocity_max <= 0)
                or np.any(self.mass_max <= 0) or np.any(self.torque_max <= 0)
                or np.any(self.torque_rate_max <= 0)):
            raise ValueError("invalid stiffness, velocity, mass, torque or torque-rate limits")
        self.reset()

    def reset(self, q_home=None, previous_torque=None):
        """Reset adaptation, posture reference, and torque-rate limiter."""
        self.K = np.clip(self.k_initial, self.k_min, self.k_max).copy()
        self.F_ff = np.zeros(6)
        self.previous_torque = np.clip(_vector(np.zeros(7) if previous_torque is None else previous_torque,
                                              7, "previous_torque"), -self.torque_max, self.torque_max)
        self.q_home = None if q_home is None and self.q_home_config is None else _vector(
            self.q_home_config if q_home is None else q_home, 7, "q_home").copy()

    def compute(self, target, obs):
        """Return bounded, rate-limited joint torque in configured joint order."""
        p = _vector(obs["position"], 3, "obs.position")
        r = rotation_matrix(obs["rotation"], "obs.rotation")
        vel = _vector(obs["velocity"], 6, "obs.velocity")
        q = _vector(obs["q"], 7, "obs.q")
        dq = _vector(obs["dq"], 7, "obs.dq")
        desired_p = _vector(target["position"], 3, "target.position")
        desired_r = rotation_matrix(target["rotation"], "target.rotation")
        desired_v = np.clip(_vector(target.get("velocity", np.zeros(6)), 6, "target.velocity"),
                            -self.velocity_max, self.velocity_max)
        desired_f = _vector(target.get("wrench", np.zeros(6)), 6, "target.wrench")
        if self.q_home is None:
            self.q_home = q.copy()

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        self.mj.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
        jac = np.vstack((jacp[:, self.dofs], jacr[:, self.dofs]))
        mass_full = np.zeros((self.model.nv, self.model.nv))
        self.mj.mj_fullM(self.model, mass_full, self.data.qM)
        mass = mass_full[np.ix_(self.dofs, self.dofs)]
        minv_jt = np.linalg.solve(mass, jac.T)
        inverse_lambda = jac @ minv_jt
        lam = np.linalg.solve(inverse_lambda + self.regularization**2 * np.eye(6), np.eye(6))
        effective_mass = np.clip(np.diag(lam), 0.0, self.mass_max)

        error = np.r_[desired_p - p, rotation_error(desired_r, r)]
        error_dot = desired_v - vel
        epsilon = error + self.kappa * error_dot
        step = self.dt / self.adaptation_period
        # Projection after each Euler update prevents hidden integrator windup.
        self.F_ff = np.clip(self.F_ff + step * self.alpha * (epsilon - self.gamma_alpha * self.F_ff),
                            -self.ff_max, self.ff_max)
        self.K = np.clip(self.K + step * self.beta * (epsilon * error - self.gamma_beta * self.K),
                         self.k_min, self.k_max)
        damping = 2 * self.zeta * np.sqrt(self.K * effective_mass)
        wrench = self.K * error + damping * error_dot + self.F_ff + desired_f
        # Dynamically consistent torque projection; damping makes it approximate
        # near singular configurations, deliberately trading accuracy for safety.
        null_projection = np.eye(7) - jac.T @ lam @ minv_jt.T
        posture = self.k_null * (self.q_home - q) - self.d_null * dq
        torque = jac.T @ wrench + null_projection @ posture + np.asarray(self.data.qfrc_bias)[self.dofs]
        if not np.all(np.isfinite(torque)):
            raise FloatingPointError("non-finite controller torque")
        torque = np.clip(torque, -self.torque_max, self.torque_max)
        delta = self.torque_rate_max * self.dt
        torque = np.clip(torque, self.previous_torque - delta, self.previous_torque + delta)
        self.previous_torque = torque.copy()
        return torque