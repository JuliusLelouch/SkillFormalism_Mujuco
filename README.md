# Adaptive peg-in-hole experiments

This is a work-in-progress MuJoCo implementation inspired by Johannsmeier,
Gerchow, and Haddadin's ICRA 2019 skill formalism and adaptive control paper.
It includes a Panda scene, environment, controller, skill graph, parameter
mappers, optimizer components, and a JSONL plotter. **Paper replication and
the required end-to-end experiments have not yet been validated.**

## Setup (Windows PowerShell)

Use Python 3.10 or later and Git. Run these commands from the workspace root
(the directory containing this README and `adaptive_peg_in_hole`). The
workspace root is the **parent** of the Python package directory; do not run
package modules from inside that directory.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements constrain MuJoCo to `>=3.1,<4`; installing them also
downgrades an existing MuJoCo 4 installation in that environment. Core
dependencies include NumPy, SciPy, PyYAML, Matplotlib, and `cma` (pycma).
Optionally install the test runner with
`.\.venv\Scripts\python.exe -m pip install pytest`, or install `nevergrad`
for its optional optimizer adapter. The commands below use the virtual
environment explicitly, so activation is not required. VS Code is configured
to select the Windows `.venv` interpreter; if an older interpreter is already
selected, use **Python: Select Interpreter** and choose that environment.

Fetch the official MuJoCo Menagerie Panda assets (network access required):

```powershell
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.assets.setup_menagerie
```

This performs a sparse checkout of the official upstream repository under
`adaptive_peg_in_hole/assets/mujoco_menagerie`; its upstream license remains
there. New checkouts are pinned to revision
`0b8773ab17a2472e819ac366cd9f73d4df352435`. The checkout is ignored by Git
and must be fetched separately. An existing checkout containing the Panda
model is reused without being updated or checked against the pin. If a failed
clone leaves an incomplete directory, remove that directory before retrying;
the setup script will not overwrite it.

To regenerate the scene with the benchmark configuration:

```powershell
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.assets.generate_scene --config adaptive_peg_in_hole/configs/paper_peg.yaml
```

This overwrites `adaptive_peg_in_hole/assets/scene.xml`. The environment can
also generate its scene in memory; both paths require the Panda assets.

## Sanity checks

To watch the nominal 0.5 mm-clearance insertion using the torque controller:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.experiments.view_insertion
```

The viewer holds the final pose until its window is closed. This diagnostic
uses the fixed-stiffness hand-picked candidate described below.

## Watch parameter learning

The learning viewer runs a real CMA-ES search instead of the hand-picked
candidate. From the workspace root, for example:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.experiments.view_learning --budget 10 --speed 3 --output learning.jsonl
```

The output file must not already exist. Each candidate is evaluated in four
simulated rollouts: one is shown in the viewer, and three run in separate
processes. The terminal reports the parameters, skill transitions, mean cost,
success rate and best observed cost. CMA-ES updates its distribution after
each complete generation of five candidates. The viewer can be closed to
stop; an incomplete candidate is not reported to the optimizer.

The defaults use the 15-second timeout and 0.1 mm radial clearance; `--speed`
is only a maximum playback rate, so simulation may run slower. Omit `--budget`
for the paper's 75 candidates (15 generations); this can take a long time.
Results need not improve or succeed. A low failure cost is not proof of a
successful insertion. The simulation perturbs hole poses and provides the
resulting pose to the skill, whereas the paper reports varying initial robot
positions. The physical geometry, controller choices and success tolerances
also differ, so this is not a validated reproduction of the paper's results.

The physics smoke tests inspect the generated model, torque
actuators, observations, contact reaction, and tilted geometry:

```powershell
.\.venv\Scripts\python.exe -m unittest adaptive_peg_in_hole.env.test_peg_in_hole_env -v
```

Run from the workspace root. These tests alone do not verify a five-node rollout.

A separate dynamic rim-jamming check simulates a tilted peg and a
collision-disabled counterfactual, reporting its criteria as JSON and using a
nonzero exit code on failure:

```powershell
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.experiments.check_jamming
```

Its measurements apply only to the sampled trajectory; they cannot prove the
absence of tunneling between discrete samples.

Run the complete diagnostic, including the 0.5 mm clearance skill rollout:

```powershell
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.experiments.run_sanity_checks --output sanity.json
```

The output path must not already exist. The diagnostic candidate deliberately
uses fixed stiffness and no insertion oscillation; it is not evidence that the
adaptive controller has been validated. Peak contact force can be high.

## Benchmark and plotting

The benchmark evaluates each candidate over four seeded pose perturbations in
spawned worker processes. For example, run five CMA-ES generations at 0.1 mm
radial clearance and generate a plot:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.experiments.run_benchmark --optimizers cma --seeds 0 --budget 25 --workers 4 --clearance 0.0001 --output benchmark.jsonl --plot benchmark.png
```

Both output paths must be new. For a faster integration-only check, add
`--duration 3`, but results from a shortened timeout are not comparable to the
15-second task. Multiple seeds are needed for confidence bands. Plot existing
compatible JSONL files from the workspace root:

```powershell
.\.venv\Scripts\python.exe -m adaptive_peg_in_hole.experiments.plot_results results/seed0.jsonl results/seed1.jsonl --output results/comparison.png
```

Replace the input paths with existing files and create the output directory
first. Each JSONL line must contain `seed` (string or integer), `optimizer`
(string), `trial_id` (nonnegative integer), and finite `best_so_far` (number).
Each optimizer/seed/trial combination must be unique and best-so-far costs
must be nonincreasing within a seed. The plotter computes pointwise 90%
Student-t confidence intervals across seeds; at least two seeds are needed for
a band. It does not extrapolate a seed beyond its final recorded trial.

## Known limitations

- TuRBO and SCBO are explicit unimplemented placeholders, not functional
  trust-region or constrained optimizers. The supplied baseline and Nevergrad
  adapters ignore constraints.
- Jamming and insertion have been checked only for specific trajectories and
  settings. These are not a general guarantee of no tunneling, stable control,
  safe contact forces, or a faithful replication of the physical experiment.
- The paper configuration makes documented simulation and interpretation
  assumptions; in particular, its 0.1 mm radial clearance is not claimed to be
  the paper's exact clearance. The polygonal hole and contact settings do not
  guarantee a specified maximum penetration under every load. See the comments
  in the configuration and scene generator before interpreting results.
- Dependency versions other than MuJoCo and the upstream asset revision are not
  locked; results are not yet a reproducible paper replication.

## Verification in this workspace

- MuJoCo 3.3.7: the sampled 0.1 mm rim-jamming check passed, with about
  0.0012 mm maximum reported contact penetration.
- The fixed-stiffness diagnostic completed n1 through n5 at 0.5 mm clearance,
  without joint-torque violations or solver warnings. Peak force was about
  90 N; this is not a hardware safety assessment.
- A five-generation CMA-ES integration run with four workers and a shortened
  3-second timeout completed 25 candidates and generated a plot. All rollouts
  failed the shortened task, so its decreasing cost is not insertion learning.
  The full 15-second run was interrupted after five candidates and is not
  verified; its partial log should not be treated as a completed benchmark."# SkillFormalism_Mujuco" 
