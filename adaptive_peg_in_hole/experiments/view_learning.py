"""Watch seeded CMA-ES evaluate real adaptive peg-in-hole rollouts.

Run as a module from the workspace root. Each candidate uses four common
perturbation seeds; the first is displayed and the others run in spawned
processes. Closing the window discards the current incomplete evaluation.
The JSONL output is created exclusively and is compatible with plot_results.
This is an experimental simulation inspired by Johannsmeier et al. (2019),
not a validated replication or a guarantee of learning or insertion success.
"""
from __future__ import annotations

import argparse
from concurrent.futures import wait
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

if __package__ in (None, "", "experiments"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adaptive_peg_in_hole.env.peg_in_hole_env import PegInHoleEnv
from adaptive_peg_in_hole.experiments import rollout as rollout_module
from adaptive_peg_in_hole.experiments.rollout import (
    DEFAULT_CONFIG, _rollout_job, load_config, make_executor, perturb_config,
    set_clearance, set_duration, trial_seeds,
)
from adaptive_peg_in_hole.optimizers.baselines import CMAESOptimizer
from adaptive_peg_in_hole.params.parameterization import ParameterMapper


class ViewerClosed(Exception):
    """The visible evaluation was interrupted; it must not be reported."""


def _environment_config(config):
    # The scene, sensor, physics and reset configuration must remain identical
    # when reusing one compiled model. The mapper may only vary runtime inputs.
    return {k: v for k, v in config.items() if k not in ("controller", "skill")}


class VisualRollout:
    """Run the unmodified rollout implementation on one reusable environment.

    The temporary adapters are process-global, so this method must be called
    from the main thread, never concurrently with another local rollout.
    Worker processes are isolated and execute the original implementation.
    """

    def __init__(self, mapped, seed, viewer=None, speed=1.0, stride=100):
        perturbed, _ = perturb_config(mapped, seed)
        self.seed, self.speed, self.stride = int(seed), speed, stride
        self.env = PegInHoleEnv(perturbed, seed=self.seed)
        self.environment_config = _environment_config(perturbed)
        self.viewer = viewer
        self.node = "n1"
        self.label = ""
        self.detail = ""
        self.next_frame = 0.0
        self.started = 0.0

    def close(self):
        self.env.close()

    def check_open(self):
        if self.viewer is not None and not self.viewer.is_running():
            raise ViewerClosed()

    def display(self, force=False):
        if self.viewer is None:
            return
        self.check_open()
        now = time.perf_counter()
        if force or now >= self.next_frame:
            set_texts = getattr(self.viewer, "set_texts", None)
            if callable(set_texts):
                set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,
                           mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           self.label + "\nNode\n" + self.detail,
                           "\n" + self.node + "\n"))
            self.viewer.sync()
            self.next_frame = time.perf_counter() + 1 / 60
            self.check_open()

    def run(self, mapped, label="", detail=""):
        self.label, self.detail, self.node = label, detail, "n1"
        self.started, self.next_frame = time.perf_counter(), 0.0
        session = self
        real_env, real_fsm = rollout_module.PegInHoleEnv, rollout_module.PegInHoleFSM

        class EnvAdapter:
            def __init__(self, config, seed):
                if seed != session.seed or _environment_config(config) != session.environment_config:
                    raise ValueError("candidate changes the reusable environment configuration")

            def __getattr__(self, name):
                return getattr(session.env, name)

            def reset(self, seed=None):
                session.check_open()
                with session.viewer.lock() if session.viewer is not None else nullcontext():
                    obs = session.env.reset(seed=seed)
                session.started = time.perf_counter()
                session.display(force=True)
                return obs

            def step(self, torque):
                session.check_open()
                with session.viewer.lock() if session.viewer is not None else nullcontext():
                    obs = session.env.step(torque)
                session.display()
                if session.viewer is not None:
                    delay = session.started + obs["time"] / session.speed - time.perf_counter()
                    while delay > 0:
                        time.sleep(min(delay, 0.01))
                        session.check_open()
                        delay = session.started + obs["time"] / session.speed - time.perf_counter()
                return obs

            def close(self):
                pass  # The session owns the model and viewer across candidates.

        class FSMAdapter(real_fsm):
            def reset(self, obs):
                target = super().reset(obs)
                session.node = self.node
                print(f"  {obs['time']:.3f}s: {self.node}", flush=True)
                return target

            def update(self, obs, dt):
                previous = self.node
                target = super().update(obs, dt)
                session.node = self.node
                if self.node != previous:
                    print(f"  {obs['time']:.3f}s: {self.node}", flush=True)
                return target

        try:
            rollout_module.PegInHoleEnv, rollout_module.PegInHoleFSM = EnvAdapter, FSMAdapter
            result = rollout_module.rollout(mapped, self.seed, self.stride, True)
            self.check_open()
            return result
        finally:
            rollout_module.PegInHoleEnv, rollout_module.PegInHoleFSM = real_env, real_fsm


def aggregate_rollouts(results):
    """Match evaluate_trial's four-rollout mean and constraint definitions."""
    if len(results) != 4:
        raise ValueError("exactly four completed rollouts are required")
    cost = float(np.mean([r["cost"] for r in results]))
    rate = float(np.mean([r["success"] for r in results]))
    warnings = sum(sum(r["solver_warnings"].values()) for r in results)
    return {"cost": cost, "success_rate": rate,
            "max_force": max(r["max_force"] for r in results),
            "constraints": [1.0 - rate, max(r["max_joint_torque_ratio"] for r in results) - 1.0, float(warnings)],
            "constraint_names": ["failure_fraction", "joint_torque_ratio_minus_one", "mujoco_warning_count"],
            "rollouts": results}


def evaluate_candidate(mapped, seeds, session, executor, label, detail, stride=100):
    """Evaluate one visible seed concurrently with the other three seeds."""
    if len(seeds) != 4 or seeds[0] != session.seed:
        raise ValueError("expected four seeds with the session seed first")
    futures = [executor.submit(_rollout_job, (mapped, seed, stride, True)) for seed in seeds[1:]]
    try:
        visible = session.run(mapped, label, detail)
        print(f"  visible: {visible['status']} ({visible['failure_reason']}); cost={visible['cost']:.6g}", flush=True)
        session.detail += f"\nvisible {visible['status']}: {visible['cost']:.5g}; waiting for workers"
        pending = set(futures)
        while pending:
            session.check_open()
            session.display()
            _, pending = wait(pending, timeout=0.05)
        session.check_open()
        return aggregate_rollouts([visible] + [future.result() for future in futures])
    finally:
        for future in futures:
            future.cancel()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0, help="optimizer and common perturbation seed")
    parser.add_argument("--budget", type=int, default=75, help="candidate evaluations (default: 15 generations of 5)")
    parser.add_argument("--workers", type=int, default=3, help="spawned workers for the three nonvisual rollouts")
    parser.add_argument("--duration", type=float, default=15.0, help="trial timeout in simulated seconds")
    parser.add_argument("--clearance", type=float, default=0.0001, help="radial clearance in metres")
    parser.add_argument("--speed", type=float, default=1.0, help="maximum visual simulation speed relative to real time (>=1)")
    parser.add_argument("--headless", action="store_true", help="run the identical displayed rollout without a window or pacing")
    parser.add_argument("--trajectory-stride", type=int, default=100)
    parser.add_argument("--hold", type=float, default=3.0, help="seconds to hold final view; 0 closes immediately")
    parser.add_argument("--output", type=Path, default=Path("learning.jsonl"), help="new JSONL file; must not exist")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.budget < 1 or args.workers < 1 or args.trajectory_stride < 1:
        parser.error("seed must be nonnegative; budget, workers and trajectory stride must be positive")
    if not math.isfinite(args.speed) or args.speed < 1 or not math.isfinite(args.hold) or args.hold < 0:
        parser.error("speed must be finite and >= 1; hold must be finite and nonnegative")
    config = load_config(args.config)
    set_clearance(config, args.clearance)
    set_duration(config, args.duration)
    # A model cannot safely be reused when candidates change geometry, reset,
    # sensors or physics. Reject such custom parameterizations up front.
    for spec in config["parameterization"]["parameters"].values():
        if spec["path"][0] not in ("controller", "skill"):
            parser.error("reusable viewer requires parameters under controller or skill")
    mapper = ParameterMapper(config)
    optimizer = CMAESOptimizer(mapper.dimension, budget=args.budget, seed=args.seed,
                               population_size=5, sigma0=0.1)
    seeds = trial_seeds(args.seed)
    print("CMA-ES minimizes mean cost; constraints <= 0 are feasible but CMA-ES ignores them.", flush=True)
    print(f"Common rollout seeds: {seeds}; speed is capped, not guaranteed. No success is guaranteed.", flush=True)
    if args.budget % 5:
        print("The final incomplete generation cannot update CMA-ES.", flush=True)
    with args.output.open("x", encoding="utf-8") as output:
        candidate = optimizer.ask()
        mapped = mapper.map(candidate)
        session = VisualRollout(mapped, seeds[0], speed=args.speed, stride=args.trajectory_stride)
        executor = None
        interrupted = False
        in_progress = True
        try:
            if args.headless:
                viewer_context = nullcontext(None)
            else:
                import mujoco.viewer
                viewer_context = mujoco.viewer.launch_passive(session.env.model, session.env.data)
            executor = make_executor(args.workers)
            with viewer_context as viewer:
                session.viewer = viewer
                if viewer is not None:
                    with viewer.lock():
                        viewer.cam.lookat[:] = session.env.hole_position + np.array([0., 0., 0.12])
                        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.1, 135, -20
                best, best_feasible = float("inf"), None
                for trial_id in range(args.budget):
                    if trial_id:
                        session.check_open()
                        candidate = optimizer.ask()
                        mapped = mapper.map(candidate)
                        in_progress = True
                    label = f"Generation {trial_id // 5 + 1}  Candidate {trial_id + 1}/{args.budget}"
                    physical = {"controller": mapped["controller"], "skill": mapped["skill"]}
                    detail = (f"fc={mapped['skill'].get('fc', 0):.3g}  s={mapped['skill'].get('s', 0):.3g}\n"
                              f"alpha={np.array2string(np.asarray(mapped['controller']['alpha']), precision=3)}\n"
                              f"beta={np.array2string(np.asarray(mapped['controller']['beta']), precision=3)}\n"
                              f"best={'none' if not math.isfinite(best) else f'{best:.5g}'}  feasible best={best_feasible}")
                    print(f"{label}; normalized={dict(zip(mapper.names, candidate.tolist()))}; params={json.dumps(physical)}", flush=True)
                    start = time.perf_counter()
                    result = evaluate_candidate(mapped, seeds, session, executor, label, detail, args.trajectory_stride)
                    session.check_open()
                    wall_time = time.perf_counter() - start
                    optimizer.tell(candidate, result["cost"], result["constraints"])
                    best = min(best, result["cost"])
                    feasible = all(value <= 0 for value in result["constraints"])
                    if feasible:
                        best_feasible = result["cost"] if best_feasible is None else min(best_feasible, result["cost"])
                    record = {"optimizer": "cma", "seed": args.seed, "trial_id": trial_id,
                              "candidate": candidate.tolist(), "parameter_names": list(mapper.names),
                              "params": physical, "config": config, "best_so_far": best,
                              "best_feasible_so_far": best_feasible, "feasible": feasible,
                              "generation": trial_id // 5 + 1, "wall_time": wall_time, **result}
                    output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                    output.flush()
                    in_progress = False
                    summary = (f"cost={result['cost']:.6g} best={best:.6g} success={result['success_rate']:.0%} "
                               f"feasible={feasible} best_feasible={best_feasible} constraints={result['constraints']}")
                    print(summary, flush=True)
                    session.detail = detail + "\n" + summary
                    session.display(force=True)
                if viewer is not None:
                    print(f"Finished; holding final view for up to {args.hold:g}s.", flush=True)
                    end = time.perf_counter() + args.hold
                    while viewer.is_running() and time.perf_counter() < end:
                        session.display()
                        time.sleep(0.05)
        except ViewerClosed:
            interrupted = True
            message = "incomplete candidate discarded; no optimizer update for it" if in_progress else "completed results retained"
            print(f"Viewer closed: {message}.", file=sys.stderr, flush=True)
        except KeyboardInterrupt:
            interrupted = True
            print("Interrupted: " + ("incomplete candidate discarded." if in_progress else "completed results retained."), file=sys.stderr, flush=True)
        finally:
            if executor is not None:
                executor.shutdown(wait=not interrupted, cancel_futures=True)
            session.close()
        return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())