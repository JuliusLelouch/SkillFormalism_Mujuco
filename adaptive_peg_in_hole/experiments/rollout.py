"""One reproducible MuJoCo rollout and four-perturbation trial evaluation.

Hole pose perturbations are expressed in world XY and as a rotation vector in
the nominal hole frame. The skill is given the resulting true hole pose. The
same four seeds are reused for every candidate of an optimizer run (common
random numbers); both geometry and sensor noise are therefore reproducible.
Numerical failures raise rather than being converted to an optimization cost.
"""
from __future__ import annotations

import copy
import math
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

# Also support running the experiment scripts directly on Windows.
if __package__ in (None, "", "experiments"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from adaptive_peg_in_hole.control.adaptive_impedance import AdaptiveImpedanceController
from adaptive_peg_in_hole.env.peg_in_hole_env import PegInHoleEnv
from adaptive_peg_in_hole.params.parameterization import ParameterMapper
from adaptive_peg_in_hole.skills.peg_in_hole_fsm import PegInHoleFSM

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "paper_peg.yaml"


def _adapt_controller_mujoco(controller, env):
    """Adapt the existing pre-4.2 controller to MuJoCo's 4.2 mass API."""
    if hasattr(env.data, "qM"):
        return

    class DataView:
        def __getattr__(self, name):
            return env.data.M if name == "qM" else getattr(env.data, name)

    class MujocoView:
        def __getattr__(self, name):
            return getattr(mujoco, name)

        def mj_jacSite(self, model, data, jacp, jacr, site):
            return mujoco.mj_jacSite(model, env.data, jacp, jacr, site)

        def mj_fullM(self, model, dst, sparse):
            return mujoco.mj_fullM(model, env.data, dst)

    controller.data = DataView()
    controller.mj = MujocoView()


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError("configuration must be a YAML mapping")
    return config


def set_clearance(config, clearance):
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("clearance must be finite and nonnegative")
    # Match the scene generator's section precedence without introducing an
    # empty nested hole that would shadow an existing top-level hole pose.
    scene = config.setdefault("scene", {})
    geometry = config.get("geometry", {})
    sections = (scene.get("hole"), geometry.get("hole"), config.get("hole"))
    hole = next((section for section in sections if isinstance(section, dict) and section), None)
    (hole if hole is not None else scene)["clearance"] = float(clearance)


def set_duration(config, duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    config.setdefault("trial", {})["t_max"] = float(duration)
    config.setdefault("skill", {})["t_max"] = float(duration)


def perturb_config(config, seed):
    """Return a copied scene/skill config and the actual sampled perturbation."""
    config = copy.deepcopy(config)
    trial = config.get("trial", {})
    xy = float(trial.get("xy_perturbation", 0.0005))
    angle = float(trial.get("orientation_jitter", math.pi / 180))
    if not np.all(np.isfinite([xy, angle])) or min(xy, angle) < 0:
        raise ValueError("perturbation magnitudes must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    offset = np.r_[rng.uniform(-xy, xy, 2), 0.0]
    # Uniformly distributed rotation vectors inside the specified angular ball.
    axis = rng.normal(size=3)
    norm = np.linalg.norm(axis)
    axis = axis / norm if norm else np.array([1., 0., 0.])
    rotvec = axis * angle * rng.random() ** (1 / 3)
    scene = config.setdefault("scene", {})
    geometry_hole = config.get("geometry", {}).get("hole", {})
    top_hole = config.get("hole", {})
    scene_hole = scene.get("hole", {})
    source_hole = next((h for h in (scene_hole, geometry_hole, top_hole) if h), {})
    position = np.asarray(source_hole.get("position", scene.get("hole_position", [0.5, 0., 0.2])), dtype=float)
    rotation = np.asarray(source_hole.get("rotation", scene.get("hole_rotation", np.diag([1., -1., -1.]))), dtype=float)
    if position.shape != (3,) or rotation.shape != (3, 3) or not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation)):
        raise ValueError("invalid nominal hole pose")
    new_rotation = rotation @ Rotation.from_rotvec(rotvec).as_matrix()
    new_position = position + offset
    # Preserve all chosen hole properties when moving it into the highest
    # priority section (depth, stop, wall dimensions, clearance, etc.).
    hole = scene["hole"] = copy.deepcopy(source_hole)
    hole["position"], hole["rotation"] = new_position.tolist(), new_rotation.tolist()
    skill = config.setdefault("skill", {})
    transform = new_rotation @ rotation.T
    if "approach_position" in skill:
        skill["approach_position"] = (new_position + transform @ (np.asarray(skill["approach_position"]) - position)).tolist()
    if "tool_rotation" in skill:
        skill["tool_rotation"] = (transform @ np.asarray(skill["tool_rotation"])).tolist()
    skill["hole_position"], skill["hole_rotation"] = new_position.tolist(), new_rotation.tolist()
    return config, {"seed": int(seed), "world_xy_offset": offset[:2].tolist(),
                    "hole_frame_rotation_vector": rotvec.tolist(),
                    "hole_position": new_position.tolist(), "hole_rotation": new_rotation.tolist()}


def rollout(config, seed=0, trajectory_stride=100, perturb=True):
    """Run to an FSM terminal state. Unexpected/numerical errors propagate."""
    if isinstance(trajectory_stride, bool) or int(trajectory_stride) != trajectory_stride or trajectory_stride < 1:
        raise ValueError("trajectory_stride must be a positive integer")
    config, perturbation = perturb_config(config, seed) if perturb else (copy.deepcopy(config), {"seed": int(seed), "unperturbed": True})
    env = PegInHoleEnv(config, seed=int(seed))
    try:
        obs = env.reset(seed=int(seed))
        controller = AdaptiveImpedanceController(env, config)
        _adapt_controller_mujoco(controller, env)
        controller.reset(q_home=obs["q"])
        fsm = PegInHoleFSM(config)
        target = fsm.reset(obs)
        dt = env.control_dt
        visited = [{"node": fsm.node, "time": 0.0}]
        trajectory = []
        torque_peak = np.zeros(7)
        max_rate = np.zeros(7)
        max_force = float(np.linalg.norm(obs["wrench"][:3]))
        max_moment = float(np.max(np.abs(obs["wrench"][3:])))
        solver_iterations = 0
        max_penetration = 0.0
        previous_torque = np.zeros(7)
        # Include warnings raised during reset/forward as well as stepping.
        warning_start = np.zeros(len(env.data.warning), dtype=int)
        warning_names = [mujoco.mjtWarning(i).name for i in range(len(warning_start))]
        steps = 0

        def verify():
            values = list(obs.values()) + list(target.values()) + [env.data.qpos, env.data.qvel, env.data.qacc, controller.K, controller.F_ff]
            if not all(np.all(np.isfinite(v)) for v in values):
                raise FloatingPointError(f"non-finite state at simulation step {steps}")
            if not np.isclose(env.data.time, steps * dt, rtol=0, atol=max(1e-9, steps * dt * 1e-10)):
                raise RuntimeError(f"simulation time reset or failed to advance at step {steps}: {env.data.time}")
            for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"):
                if name in warning_names and env.data.warning[warning_names.index(name)].number > warning_start[warning_names.index(name)]:
                    raise FloatingPointError(f"MuJoCo {name} at simulation step {steps}")

        def sample():
            return {"time": float(obs["time"]), "node": fsm.node,
                    "position": obs["position"].tolist(), "tip_position": obs["tip_position"].tolist(),
                    "wrench": obs["wrench"].tolist(), "torque": previous_torque.tolist()}

        verify()
        trajectory.append(sample())
        # A guard also catches FSM bugs that fail to terminate on time.
        max_steps = math.ceil(fsm.t_max / dt) + 2
        while fsm.status == "running" and steps < max_steps:
            torque = controller.compute(target, obs)
            if not np.all(np.isfinite(torque)):
                raise FloatingPointError(f"non-finite torque at step {steps}")
            torque_peak = np.maximum(torque_peak, np.abs(torque))
            max_rate = np.maximum(max_rate, np.abs(torque - previous_torque) / dt)
            previous_torque = torque.copy()
            obs = env.step(torque)
            steps += 1
            verify()
            max_force = max(max_force, float(np.linalg.norm(obs["wrench"][:3])))
            max_moment = max(max_moment, float(np.max(np.abs(obs["wrench"][3:]))))
            if env.data.ncon:
                max_penetration = max(max_penetration, max(0., -min(float(c.dist) for c in env.data.contact[:env.data.ncon])))
            solver_iterations = max(solver_iterations, int(np.max(env.data.solver_niter)))
            previous_node = fsm.node
            target = fsm.update(obs, dt)
            verify()
            if fsm.node != previous_node:
                visited.append({"node": fsm.node, "time": float(obs["time"])})
            if steps % trajectory_stride == 0 or fsm.node != previous_node or fsm.status != "running":
                trajectory.append(sample())
        if fsm.status == "running" or fsm.cost is None or not math.isfinite(fsm.cost):
            raise RuntimeError("FSM failed to produce a finite terminal cost")
        warnings = {name: int(w.number - start) for name, w, start in zip(warning_names, env.data.warning, warning_start) if w.number > start}
        return {"status": fsm.status, "success": fsm.status == "success", "failure_reason": fsm.failure_reason,
                "cost": float(fsm.cost), "insertion_time": fsm.insertion_time, "elapsed_time": float(fsm.elapsed_time),
                "steps": steps, "perturbation": perturbation, "visited_nodes": visited, "trajectory": trajectory,
                "finite": True, "max_force": max_force, "max_external_torque": max_moment,
                "max_abs_joint_torque": torque_peak.tolist(), "max_joint_torque_rate": max_rate.tolist(),
                "max_joint_torque_ratio": float(np.max(torque_peak / env.TORQUE_LIMITS)),
                "max_controller_torque_ratio": float(np.max(torque_peak / controller.torque_max)),
                "max_torque_rate_ratio": float(np.max(max_rate / controller.torque_rate_max)),
                "solver_max_iterations": solver_iterations, "solver_warnings": warnings,
                "max_contact_penetration": max_penetration}
    finally:
        env.close()


def _rollout_job(job):
    return rollout(*job)


def trial_seeds(seed):
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(int(seed)).spawn(4)]


def evaluate_trial(config, candidate, seed, executor=None, trajectory_stride=100):
    """Map a candidate, evaluate four rollouts, and return cost and constraints.

    Constraints <= 0 are feasible: failed-rollout fraction, peak commanded
    joint torque ratio minus one, and number of MuJoCo warnings. The current
    baseline optimizers accept but do not use them.
    """
    mapped = ParameterMapper(config).map(candidate)
    jobs = [(mapped, s, trajectory_stride, True) for s in trial_seeds(seed)]
    results = list(map(_rollout_job, jobs) if executor is None else executor.map(_rollout_job, jobs))
    cost = float(np.mean([r["cost"] for r in results]))
    rate = float(np.mean([r["success"] for r in results]))
    warnings = sum(sum(r["solver_warnings"].values()) for r in results)
    return {"cost": cost, "success_rate": rate, "max_force": max(r["max_force"] for r in results),
            "constraints": [1.0 - rate, max(r["max_joint_torque_ratio"] for r in results) - 1.0, float(warnings)],
            "constraint_names": ["failure_fraction", "joint_torque_ratio_minus_one", "mujoco_warning_count"],
            "rollouts": results}


def make_executor(workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))