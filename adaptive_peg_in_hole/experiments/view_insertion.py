"""Visualize the nominal 0.5 mm insertion with the real torque controller.

This diagnostic uses the fixed-stiffness candidate from run_sanity_checks,
not an optimized adaptive policy. Close the window to stop the simulation.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import time

import numpy as np
import mujoco.viewer

from adaptive_peg_in_hole.control.adaptive_impedance import AdaptiveImpedanceController
from adaptive_peg_in_hole.env.peg_in_hole_env import PegInHoleEnv
from adaptive_peg_in_hole.experiments.rollout import DEFAULT_CONFIG, load_config, set_clearance
from adaptive_peg_in_hole.experiments.run_sanity_checks import hand_candidate
from adaptive_peg_in_hole.params.parameterization import ParameterMapper
from adaptive_peg_in_hole.skills.peg_in_hole_fsm import PegInHoleFSM


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="run without a viewer for testing")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("seed must be nonnegative")

    config = load_config(args.config)
    set_clearance(config, 0.0005)
    mapper = ParameterMapper(config)
    config = mapper.map(hand_candidate(mapper))
    env = PegInHoleEnv(config, seed=args.seed)
    try:
        obs = env.reset(seed=args.seed)
        controller = AdaptiveImpedanceController(env, config)
        controller.reset(q_home=obs["q"])
        fsm = PegInHoleFSM(config)
        target = fsm.reset(obs)
        viewer_context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(env.model, env.data)
        with viewer_context as viewer:
            if viewer is not None:
                viewer.cam.lookat[:] = env.hole_position + np.array([0., 0., 0.12])
                viewer.cam.distance = 1.1
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -20
                viewer.sync()
            print("Starting insertion: n1", flush=True)
            start = time.perf_counter()
            next_frame = start
            while fsm.status == "running" and (viewer is None or viewer.is_running()):
                torque = controller.compute(target, obs)
                obs = env.step(torque)
                previous = fsm.node
                target = fsm.update(obs, env.control_dt)
                if fsm.node != previous:
                    print(f"{obs['time']:.3f}s: {fsm.node}", flush=True)
                if viewer is not None and time.perf_counter() >= next_frame:
                    viewer.sync()
                    next_frame = time.perf_counter() + 1 / 60
                if viewer is not None:
                    delay = start + obs["time"] - time.perf_counter()
                    if delay > 0:
                        time.sleep(min(delay, 0.01))
            print(f"Result: {fsm.status}; reason: {fsm.failure_reason}; simulated time: {obs['time']:.3f}s", flush=True)
            if viewer is not None:
                print("Close the viewer window when finished.", flush=True)
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.05)
            return 0 if fsm.status == "success" else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())