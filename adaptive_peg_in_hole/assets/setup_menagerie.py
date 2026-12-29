"""Fetch the official MuJoCo Menagerie Panda assets, without a substitute model.

Run ``python assets/setup_menagerie.py`` from any working directory.  The
repository and its upstream license remain in assets/mujoco_menagerie.  An
existing checkout is never overwritten or updated implicitly.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "mujoco_menagerie"
URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
REVISION = "0b8773ab17a2472e819ac366cd9f73d4df352435"


def setup_menagerie(destination: Path = DESTINATION) -> Path:
    destination = Path(destination).resolve()
    panda = destination / "franka_emika_panda" / "panda.xml"
    if panda.is_file():
        return panda
    if destination.exists():
        raise FileExistsError(f"Incomplete checkout at {destination}; remove it or choose another destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", URL, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "sparse-checkout", "set", "franka_emika_panda"], check=True)
        subprocess.run(["git", "-C", str(destination), "fetch", "--depth", "1", "origin", REVISION], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", "FETCH_HEAD"], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not fetch official Menagerie to {destination}; install git and check network access. An incomplete checkout may need removal.") from exc
    if not panda.is_file():
        raise FileNotFoundError(f"Official Panda MJCF not found at {panda}")
    return panda


if __name__ == "__main__":
    print(setup_menagerie())