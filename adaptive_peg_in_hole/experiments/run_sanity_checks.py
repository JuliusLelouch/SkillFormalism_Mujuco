"""Run an honest 0.5 mm clearance rollout and a separate jamming checker.

The optional independent checker is a Python script that exits zero on pass;
its stdout/stderr are included verbatim. Missing is reported as unverified, not
as a pass. A successful command requires both checks to pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

if __package__ in (None, "", "experiments"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from adaptive_peg_in_hole.experiments.rollout import DEFAULT_CONFIG, load_config, rollout, set_clearance, set_duration
from adaptive_peg_in_hole.params.parameterization import ParameterMapper


def hand_candidate(mapper):
    """Nominal 0.5 mm-clearance candidate, not an optimized or robust policy.

    Disable adaptation and insertion oscillation for this diagnostic. With the
    default approach offset and 60 mm peg, the chosen initial tilt places the
    tip near the opening before contact; the lower speed and force setpoint
    reduce contact transients. Values are normalized and other configurations
    may map them to different physical parameters.
    """
    selected = {"s": .075, "fc": .3, "phi_init": .6, "a_t": 0., "a_r": 0.}
    values = []
    for name in mapper.names:
        if name.startswith("alpha_") or name.startswith("beta_"):
            values.append(0.)
        else:
            values.append(selected.get(name, .5))
    return values


def jamming_check(path=None):
    root = Path(__file__).resolve().parents[1]
    candidates = [root / "experiments" / "check_jamming.py", root / "experiments" / "jamming_checker.py",
                  root / "env" / "check_jamming.py", root / "env" / "jamming_checker.py"]
    checker = Path(path) if path else next((p for p in candidates if p.is_file()), None)
    if checker is None:
        return {"status": "unverified", "reason": "no separate jamming checker found"}
    if not checker.is_file():
        raise FileNotFoundError(f"jamming checker does not exist: {checker}")
    completed = subprocess.run([sys.executable, str(checker.resolve())], cwd=str(root),
                               text=True, capture_output=True, check=False)
    return {"status": "passed" if completed.returncode == 0 else "failed", "checker": str(checker),
            "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=None, help="optional reduced timeout in seconds")
    parser.add_argument("--trajectory-stride", type=int, default=100)
    parser.add_argument("--jamming-checker", type=Path, help="separate Python checker, exit 0 on pass")
    parser.add_argument("--output", type=Path, help="optional new JSON output; must not exist")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.trajectory_stride < 1:
        parser.error("seed must be nonnegative and trajectory stride positive")
    if args.output and args.output.exists():
        parser.error("output must not already exist")
    config = load_config(args.config)
    set_clearance(config, .0005)
    if args.duration is not None:
        set_duration(config, args.duration)
    mapper = ParameterMapper(config)
    candidate = hand_candidate(mapper)
    jam = jamming_check(args.jamming_checker)
    result = rollout(mapper.map(candidate), seed=args.seed, trajectory_stride=args.trajectory_stride, perturb=False)
    sequence = [item["node"] for item in result["visited_nodes"]]
    passed = (result["success"] and sequence == ["n1", "n2", "n3", "n4", "n5"]
              and result["max_joint_torque_ratio"] <= 1 + 1e-9
              and result["max_torque_rate_ratio"] <= 1 + 1e-9 and not result["solver_warnings"])
    report = {"status": "passed" if passed and jam["status"] == "passed" else "not_passed",
              "clearance": .0005, "seed": args.seed, "candidate": candidate, "parameter_names": list(mapper.names),
              "rollout_check": "passed" if passed else "failed", "jamming_check": jam, "rollout": result}
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(text + "\n")
    print(text)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())