"""Dynamic 0.1 mm radial-clearance rim-jamming check; no files are written.

Run from the workspace root with .venv/Scripts/python.exe and this script's
path.  The tilted initial joint configuration and hole placement are set
kinematically *only before* either simulation.  Thereafter the real Panda is
torque controlled for four seconds.  The second, otherwise identical run
disables peg/hole collisions as a counterfactual, not as the verification run.

Penetration is the largest negative MuJoCo contact distance, sampled after
every 1 ms physics step.  An independent, discretized surface-point/box test
is also sampled every 10 ms; it can miss overlap between samples and is not a
proof of continuous collision detection.  PASS only describes this particular
trajectory and load, not all possible speeds, poses, or contact forces.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control.adaptive_impedance import AdaptiveImpedanceController
from env.peg_in_hole_env import PegInHoleEnv


DT = 0.001
DURATION = 4.0
TRAVEL = 0.015
SPEED = 0.005
TILT = math.radians(10.0)
PENETRATION_LIMIT = 0.00005  # Prompt: well below 0.05 mm; strict upper bound.


def controller_for_env(env):
    controller = AdaptiveImpedanceController(env, {
        "K_initial": [2000, 2000, 2000, 200, 200, 200],
        "K_max": [2000, 2000, 2000, 200, 200, 200],
        "alpha": 0, "beta": 0, "zeta": 1.0,
    })
    # MuJoCo 4.2 changed both qM and mj_fullM's argument order. Adapt just
    # this experiment; controller math and repository files remain unchanged.
    if not hasattr(env.data, "qM"):
        class DataAdapter:
            def __getattr__(self, name):
                return env.data if name == "qM" else getattr(env.data, name)

        class MujocoAdapter:
            def __getattr__(self, name):
                return getattr(mujoco, name)

            @staticmethod
            def mj_fullM(model, destination, data):
                return mujoco.mj_fullM(model, data, destination)

        controller.data = DataAdapter()
        controller.mj = MujocoAdapter()
    return controller


def peg_wall_contacts(env):
    """Return wall-only wrench, count and maximum signed-distance overlap."""
    force = np.zeros(3)
    count = 0
    penetration = 0.0
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        if a in env.peg_geom_ids and b in env.wall_ids:
            sign = -1
        elif b in env.peg_geom_ids and a in env.wall_ids:
            sign = 1
        else:
            continue
        count += 1
        penetration = max(penetration, -float(c.dist))
        local = np.zeros(6)
        mujoco.mj_contactForce(env.model, env.data, i, local)
        force += sign * (np.asarray(c.frame).reshape(3, 3).T @ local[:3])
    return force, count, penetration


def surface_overlap(env):
    """Sample physical peg surface against all actual wall boxes in world frame.

    Signed box distance is exact for each sampled point; its maximum negative
    value is only a lower bound on the actual maximum intersection depth.
    Include both shaft and tapered chamfer, and both end caps.
    """
    z = np.r_[np.linspace(0, 0.0595, 61), 0.05975, 0.060]
    radius = np.where(z <= 0.0595, 0.010, 0.010 - (z - 0.0595))
    # 32 angles match the actual chamfer mesh vertices. Intermediate angular
    # samples on an ideal circle would lie outside the polygonal chamfer.
    theta = np.arange(32) * (2 * np.pi / 32)
    points = np.column_stack((
        (radius[:, None] * np.cos(theta)).ravel(),
        (radius[:, None] * np.sin(theta)).ravel(),
        np.broadcast_to(z[:, None], (len(z), len(theta))).ravel(),
    ))
    # Cap interiors catch a wall contained within an end disk.
    radial = np.linspace(0, 1, 11)
    for height, r in ((0.0, 0.010), (0.060, 0.0095)):
        points = np.vstack((points, np.column_stack((
            (r * radial[:, None] * np.cos(theta)).ravel(),
            (r * radial[:, None] * np.sin(theta)).ravel(),
            np.full(len(radial) * len(theta), height),
        ))))
    mount = env.data.site_xpos[env.mount_site_id]
    rotation = env.data.site_xmat[env.mount_site_id].reshape(3, 3)
    world = points @ rotation.T + mount
    max_overlap = 0.0
    for geom in env.wall_ids:
        box_rotation = env.data.geom_xmat[geom].reshape(3, 3)
        local = (world - env.data.geom_xpos[geom]) @ box_rotation
        inside_depth = np.min(env.model.geom_size[geom] - np.abs(local), axis=1)
        max_overlap = max(max_overlap, float(np.max(inside_depth)))
    return max_overlap


def setup():
    q = PegInHoleEnv.DEFAULT_Q.copy()
    q[5] -= TILT
    # Probe only establishes a reproducible initial pose; it is not a rollout.
    probe = PegInHoleEnv({"env": {"initial_q": q.tolist()}})
    obs = probe.observe()
    tip = obs["tip_position"]
    hole = [float(tip[0]), float(tip[1]), float(tip[2] - 0.003)]
    probe.close()
    config = {"env": {"initial_q": q.tolist(), "control_dt": DT},
              "scene": {"hole": {"position": hole, "clearance": 0.0001}},
              "physics": {"timestep": DT}}
    return config


def rollout(config, collisions=True):
    env = PegInHoleEnv(config, seed=0)
    env.wall_ids = frozenset(int(i) for i in env.hole_geom_ids
                             if (mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(i)) or "").startswith("hole_wall_"))
    if not collisions:
        # Disable the hole only; retain robot/other contacts and identical dynamics.
        env.model.geom_contype[env.hole_geom_ids] = 0
        env.model.geom_conaffinity[env.hole_geom_ids] = 0
        mujoco.mj_forward(env.model, env.data)
    obs = env.observe()
    initial = {key: obs[key].copy() for key in ("position", "rotation", "tip_position")}
    start_force, start_count, start_overlap = peg_wall_contacts(env)
    initial_sample_overlap = surface_overlap(env)
    controller = controller_for_env(env)
    # Begin with gravity compensation already applied, rather than deliberately
    # dropping the robot while the controller's torque-rate limiter ramps up.
    controller.reset(q_home=obs["q"], previous_torque=env.data.qfrc_bias[env.dof_indices])
    max_pen = max_sample_pen = max_force = max_torque_fraction = 0.0
    max_depth = -float("inf")
    max_tip_axis_wall_projection = 0.0
    stop_contact_steps = 0
    stop_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "hole_stop")
    wall0 = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "hole_wall_00")
    opening_apothem = float(env.model.geom_pos[wall0, 0] - env.model.geom_size[wall0, 0])
    wall_angles = np.arange(32) * (2 * np.pi / 32)
    wall_normals = np.column_stack((np.cos(wall_angles), np.sin(wall_angles)))
    peak_depth_step = 0.0
    prev_depth = env.hole_position[2] - obs["tip_position"][2]
    first_contact_time = None
    contact_steps = 0
    tail_forces = []
    tail_depths = []
    warnings_before = [int(w.number) for w in env.data.warning]
    for step in range(round(DURATION / DT)):
        t = step * DT
        travel = min(TRAVEL, SPEED * (t + DT))
        target = {"position": initial["position"] + [0, 0, -travel],
                  "rotation": initial["rotation"],
                  "velocity": np.zeros(6)}
        torque = controller.compute(target, obs)
        max_torque_fraction = max(max_torque_fraction, float(np.max(np.abs(torque) / env.TORQUE_LIMITS)))
        obs = env.step(torque)
        if not all(np.all(np.isfinite(v)) for v in obs.values()):
            raise FloatingPointError("non-finite simulation state")
        force, count, pen = peg_wall_contacts(env)
        max_pen = max(max_pen, pen)
        max_force = max(max_force, float(np.linalg.norm(force)))
        depth = float(env.hole_position[2] - obs["tip_position"][2])
        max_depth = max(max_depth, depth)
        if depth > 0:
            xy = obs["tip_position"][:2] - env.hole_position[:2]
            max_tip_axis_wall_projection = max(max_tip_axis_wall_projection, float(np.max(wall_normals @ xy)))
        if any((int(c.geom1) == stop_id and int(c.geom2) in env.peg_geom_ids)
               or (int(c.geom2) == stop_id and int(c.geom1) in env.peg_geom_ids)
               for c in env.data.contact[:env.data.ncon]):
            stop_contact_steps += 1
        peak_depth_step = max(peak_depth_step, abs(depth - prev_depth))
        prev_depth = depth
        if count:
            contact_steps += 1
            if first_contact_time is None:
                first_contact_time = obs["time"]
        if collisions and (step % 10 == 0 or step == round(DURATION / DT) - 1):
            max_sample_pen = max(max_sample_pen, surface_overlap(env))
        if t >= DURATION - 0.5:
            tail_forces.append(float(force[2]))
            tail_depths.append(depth)
    final_tilt = math.degrees(math.acos(np.clip(-obs["rotation"][2, 2], -1, 1)))
    warnings = [int(w.number) - before for w, before in zip(env.data.warning, warnings_before)]
    result = {
        "initial_tip_above_surface_mm": float((initial["tip_position"][2] - env.hole_position[2]) * 1000),
        "initial_tilt_deg": math.degrees(math.acos(np.clip(-initial["rotation"][2, 2], -1, 1))),
        "initial_wall_contacts": start_count,
        "initial_contact_penetration_mm": start_overlap * 1000,
        "initial_sampled_overlap_mm": initial_sample_overlap * 1000,
        "duration_s": float(obs["time"]),
        "first_wall_contact_s": first_contact_time,
        "wall_contact_steps": contact_steps,
        "bottom_stop_contact_steps": stop_contact_steps,
        "wall_count": len(env.wall_ids),
        "opening_apothem_mm": opening_apothem * 1000,
        "max_tip_axis_wall_projection_below_rim_mm": max_tip_axis_wall_projection * 1000,
        "peak_wall_force_N": max_force,
        "mean_upward_wall_force_last_0_5s_N": float(np.mean(tail_forces)),
        "min_upward_wall_force_last_0_5s_N": float(np.min(tail_forces)),
        "max_contact_penetration_mm": max_pen * 1000,
        "max_sampled_surface_overlap_mm": max_sample_pen * 1000,
        "max_tip_depth_below_rim_mm": max_depth * 1000,
        "final_tip_depth_below_rim_mm": depth * 1000,
        "tail_tip_depth_range_mm": float(np.ptp(tail_depths) * 1000),
        "max_tip_depth_change_per_step_mm": peak_depth_step * 1000,
        "final_tilt_deg": final_tilt,
        "max_torque_fraction_of_limit": max_torque_fraction,
        "mujoco_warning_count_by_type": warnings,
        "final_mount_downward_travel_mm": float((initial["position"][2] - obs["position"][2]) * 1000),
    }
    env.close()
    return result


def main():
    config = setup()
    jam = rollout(config, collisions=True)
    free = rollout(config, collisions=False)
    # The 1 N / 0.5 s, 2 mm and 2 degree checks are explicit sanity-test
    # criteria, not claims about the paper's physical jam definition.  The
    # independent unloaded counterfactual rejects a stalled/saturated robot.
    checks = {
        "clean_initial_pose": jam["initial_wall_contacts"] == 0 and jam["initial_sampled_overlap_mm"] == 0,
        "actual_wall_contact": jam["first_wall_contact_s"] is not None,
        "sustained_upward_resistance_over_1N": jam["min_upward_wall_force_last_0_5s_N"] > 1.0,
        "counterfactual_moves_2mm_farther": free["final_tip_depth_below_rim_mm"] - jam["final_tip_depth_below_rim_mm"] > 2.0,
        "counterfactual_reaches_within_2mm_of_command": abs(free["final_mount_downward_travel_mm"] - TRAVEL * 1000) < 2.0,
        "still_tilted_over_2deg": jam["final_tilt_deg"] > 2.0,
        "contact_penetration_below_0_05mm": jam["max_contact_penetration_mm"] < PENETRATION_LIMIT * 1000,
        "sampled_overlap_below_0_05mm": jam["max_sampled_surface_overlap_mm"] < PENETRATION_LIMIT * 1000,
        "correct_32_wall_0_1mm_clearance_geometry": jam["wall_count"] == 32 and abs(jam["opening_apothem_mm"] - 10.1) < 1e-6,
        "tip_axis_stays_inside_wall_planes_below_rim": jam["max_tip_axis_wall_projection_below_rim_mm"] < jam["opening_apothem_mm"],
        "tip_never_reaches_bottom": jam["max_tip_depth_below_rim_mm"] < 35.0,
        "no_bottom_stop_contact": jam["bottom_stop_contact_steps"] == 0,
        "no_simulator_warnings": not any(jam["mujoco_warning_count_by_type"] + free["mujoco_warning_count_by_type"]),
        "full_simulation_duration": abs(jam["duration_s"] - DURATION) < DT / 2 and abs(free["duration_s"] - DURATION) < DT / 2,
    }
    result = {"status": "PASS" if all(checks.values()) else "FAIL",
              "scope": "This trajectory only; discrete contact/point sampling cannot prove absence of tunneling between steps.",
              "mujoco_version": mujoco.__version__, "physics_dt_s": DT,
              "radial_clearance_mm": 0.1, "commanded_travel_mm": TRAVEL * 1000,
              "commanded_speed_mm_s": SPEED * 1000, "checks": checks,
              "collision_enabled": jam, "collision_disabled_counterfactual": free}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}))
        code = 1
    raise SystemExit(code)