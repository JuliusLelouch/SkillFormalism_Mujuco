"""Run seeded optimizers with four spawned rollout workers per candidate.

Constraints are recorded and sent to tell(), but all implemented optimizers
currently ignore them. TuRBO and SCBO are explicit unimplemented placeholders.
Logs are created exclusively, not appended to or silently overwritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, "", "experiments"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from adaptive_peg_in_hole.experiments.rollout import (DEFAULT_CONFIG, evaluate_trial, load_config,
                                                      make_executor, set_clearance, set_duration)
from adaptive_peg_in_hole.optimizers.baselines import CMAESOptimizer, GPBOOptimizer, LHSOptimizer, PSOOptimizer
from adaptive_peg_in_hole.optimizers.modern import NevergradOptimizer, SCBOOptimizer, TuRBOOptimizer
from adaptive_peg_in_hole.params.parameterization import ParameterMapper

OPTIMIZERS = {"lhs": LHSOptimizer, "cma": CMAESOptimizer, "pso": PSOOptimizer,
              "gpbo": GPBOOptimizer, "nevergrad": NevergradOptimizer,
              "turbo": TuRBOOptimizer, "scbo": SCBOOptimizer}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--optimizers", nargs="+", choices=sorted(OPTIMIZERS), default=["cma"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--budget", type=int, default=75, help="candidate evaluations per optimizer and seed; CMA 25 = 5 generations")
    parser.add_argument("--workers", type=int, default=4, help="spawned rollout processes")
    parser.add_argument("--clearance", type=float, default=None, help="override radial clearance in metres")
    parser.add_argument("--duration", type=float, default=None, help="override trial timeout in seconds (for reduced smoke tests)")
    parser.add_argument("--trajectory-stride", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("benchmark.jsonl"), help="new JSONL output (must not exist)")
    parser.add_argument("--plot", type=Path, help="optional output plot; must not exist")
    args = parser.parse_args(argv)
    if args.budget < 1 or args.workers < 1 or args.trajectory_stride < 1 or any(s < 0 for s in args.seeds):
        parser.error("budget, workers and trajectory stride must be positive; seeds must be nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.optimizers)) != len(args.optimizers):
        parser.error("duplicate seeds or optimizers would create duplicate trial IDs")
    if args.plot and (args.plot.exists() or args.plot.resolve() == args.output.resolve()):
        parser.error("plot path must not exist or equal the JSONL path")
    config = load_config(args.config)
    if args.clearance is not None:
        set_clearance(config, args.clearance)
    if args.duration is not None:
        set_duration(config, args.duration)
    mapper = ParameterMapper(config)
    # Instantiate all optimizers first, so missing optional dependencies and
    # unsupported algorithms do not leave a misleading empty results file.
    runs = [(name, seed, OPTIMIZERS[name](mapper.dimension, budget=args.budget, seed=seed))
            for name in args.optimizers for seed in args.seeds]
    print("Constraints <= 0 are feasible; implemented optimizers ignore constraints.", file=sys.stderr, flush=True)
    with args.output.open("x", encoding="utf-8") as output, make_executor(args.workers) as executor:
        for name, seed, optimizer in runs:
            best = float("inf")
            for trial_id in range(args.budget):
                candidate = optimizer.ask()
                start = time.perf_counter()
                try:
                    result = evaluate_trial(config, candidate, seed, executor, args.trajectory_stride)
                except Exception:
                    print(f"ERROR: optimizer={name} seed={seed} trial_id={trial_id} candidate={candidate.tolist()}; no synthetic cost recorded", file=sys.stderr, flush=True)
                    raise
                wall_time = time.perf_counter() - start
                optimizer.tell(candidate, result["cost"], result["constraints"])
                best = min(best, result["cost"])
                mapped = mapper.map(candidate)
                record = {"optimizer": name, "seed": seed, "trial_id": trial_id,
                          "candidate": candidate.tolist(), "parameter_names": list(mapper.names),
                          "params": {"controller": mapped["controller"], "skill": mapped["skill"]},
                          "config": config, "best_so_far": best, "wall_time": wall_time, **result}
                output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                output.flush()
                print(f"{name} seed={seed} trial={trial_id} cost={result['cost']:.6g} best={best:.6g} success={result['success_rate']:.0%} constraints={result['constraints']}", flush=True)
    if args.plot:
        from adaptive_peg_in_hole.experiments.plot_results import load_records, plot_results
        plot_results(load_records([args.output]), args.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())