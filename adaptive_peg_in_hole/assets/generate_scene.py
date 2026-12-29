"""Generate a torque-controlled Menagerie Panda peg-in-hole MJCF.

World frame: right-handed, +Z up; the default hole insertion is world -Z. The
hole surface is ``hole_position``. Optionally ``hole.rotation`` or
``scene.hole_rotation`` is a 3x3 proper rotation whose columns define the
hole task frame in world, with its +Z pointing into the hole. Its bottom is
surface + rotation[:, 2]*depth. The default rotation is diag(1,-1,-1).
The rigid peg projects along the Panda hand's local +Z, normally downward.
``peg_mount`` is the controlled end-effector frame and ``peg_tip`` is the
center of the physical tip. Both sites rotate with the hand.

The 32 tangent box walls form a circumscribed polygon: the requested radius is
the apothem, so at corners the opening is larger by radius*(sec(pi/32)-1).
The tip is a 32-sided convex frustum approximation of the chamfer, not a
perfect circular cone. There is deliberately no artificial concave mesh.

Public entry points: ``scene_xml(config, output_path=None)`` and
``generate_scene(config=None, output_path=None)``. Run this file directly to
write scene.xml; ``--config`` optionally loads YAML, ``--output`` changes it.
An official checkout is required; run setup_menagerie.py if it is missing.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
PANDA_XML = HERE / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"
DEFAULT_SCENE = HERE / "scene.xml"
JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
ACTUATOR_NAMES = tuple(f"actuator{i}" for i in range(1, 8))
PEG_GEOM_NAMES = ("peg_shaft", "peg_chamfer")
WALL_COUNT = 32


def _section(config, *names):
    value = config
    for name in names:
        if not isinstance(value, dict):
            return {}
        value = value.get(name, {})
    return value if isinstance(value, dict) else {}


def _get(config, name, default, *sections):
    """Look up explicit sections before the top-level fallback."""
    for path in sections:
        section = _section(config, *path)
        if name in section:
            return section[name]
    return config.get(name, default)


def _vec(values):
    return " ".join(f"{float(v):.12g}" for v in values)


def _hole_axes(rotation):
    """Convert the insertion-down task frame to the MJCF body's +Z-up frame."""
    try:
        rows = [[float(v) for v in row] for row in rotation]
        if len(rows) != 3 or any(len(row) != 3 for row in rows):
            raise ValueError
        cols = [[rows[i][j] for i in range(3)] for j in range(3)]
        if not all(math.isfinite(x) for col in cols for x in col):
            raise ValueError
        for i in range(3):
            for j in range(3):
                if abs(sum(a * b for a, b in zip(cols[i], cols[j])) - (i == j)) > 1e-6:
                    raise ValueError
        cross = [cols[0][1] * cols[1][2] - cols[0][2] * cols[1][1], cols[0][2] * cols[1][0] - cols[0][0] * cols[1][2], cols[0][0] * cols[1][1] - cols[0][1] * cols[1][0]]
        if sum(a * b for a, b in zip(cross, cols[2])) < 0.999999:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("hole rotation must be a finite right-handed orthonormal 3x3 matrix") from None
    return cols[0] + [-v for v in cols[1]]


def scene_xml(config: dict | None = None, output_path: str | Path | None = None) -> str:
    config = config or {}
    panda = Path(_get(config, "panda_xml", PANDA_XML, ("assets",), ("scene",))).expanduser().resolve()
    if not panda.is_file():
        raise FileNotFoundError(f"Official Menagerie Panda missing at {panda}; run assets/setup_menagerie.py or set panda_xml")
    peg_sections = (("scene", "peg"), ("geometry", "peg"), ("peg",), ("scene",), ("geometry",))
    hole_sections = (("scene", "hole"), ("geometry", "hole"), ("hole",), ("scene",), ("geometry",))
    physics_sections = (("scene", "physics"), ("env", "physics"), ("physics",), ("env",), ("scene",))
    radius = float(_get(config, "peg_radius", float(_get(config, "peg_diameter", 0.02, *peg_sections)) / 2, *peg_sections))
    # Also accept the concise names inside the peg section.
    peg = next((_section(config, *p) for p in peg_sections[:3] if _section(config, *p)), {})
    radius = float(peg.get("radius", float(peg.get("diameter", 2 * radius)) / 2))
    length = float(peg.get("length", _get(config, "peg_length", 0.06, *peg_sections)))
    chamfer = float(peg.get("chamfer", _get(config, "chamfer", 0.0005, *peg_sections)))
    clearance = float(_get(config, "clearance", _get(config, "radial_clearance", 0.0005, *hole_sections), *hole_sections))
    hole = next((_section(config, *p) for p in hole_sections[:3] if _section(config, *p)), {})
    depth = float(hole.get("depth", _get(config, "hole_depth", 0.035, *hole_sections)))
    position = hole.get("position", _get(config, "hole_position", [0.5, 0, 0.2], *hole_sections))
    hole_rotation = hole.get("rotation", _get(config, "hole_rotation", [[1, 0, 0], [0, -1, 0], [0, 0, -1]], *hole_sections))
    hole_xyaxes = _hole_axes(hole_rotation)
    wall_thickness = float(hole.get("wall_thickness", _get(config, "wall_thickness", 0.025, *hole_sections)))
    timestep = float(_get(config, "timestep", 0.001, *physics_sections))
    friction_value = _get(config, "friction", 0.5, *physics_sections)
    friction = [float(friction_value), 0.005, 0.0001] if isinstance(friction_value, (int, float)) else [float(x) for x in friction_value]
    mount_offset = float(peg.get("mount_offset", _get(config, "mount_offset", 0.105, *peg_sections)))
    if len(position) != 3 or not all(math.isfinite(float(x)) for x in position):
        raise ValueError("hole_position must have three finite coordinates")
    if not (all(math.isfinite(x) for x in (radius, length, chamfer, clearance, depth, wall_thickness, timestep, mount_offset)) and radius > 0 and length > chamfer > 0 and chamfer < radius and clearance >= 0 and depth > 0 and wall_thickness > 0 and timestep > 0 and len(friction) == 3 and all(math.isfinite(x) and x >= 0 for x in friction)):
        raise ValueError("invalid peg, hole, timestep, or friction dimensions")

    root = ET.parse(panda).getroot()
    root.set("model", "panda_peg_in_hole")
    compiler = root.find("compiler")
    meshdir = (panda.parent / compiler.get("meshdir", "")).resolve()
    # Relative paths make generated scene.xml relocatable together with its assets;
    # an in-memory MJCF instead needs an absolute mesh directory.
    compiler.set("meshdir", os.path.relpath(meshdir, Path(output_path).resolve().parent).replace("\\", "/") if output_path else str(meshdir).replace("\\", "/"))
    option = root.find("option")
    option.attrib.update(timestep=str(timestep), integrator="implicitfast", solver="Newton", cone="elliptic", noslip_iterations="3", iterations="100")
    # Fix open fingers to the hand. This prevents slip and removes free finger DOFs.
    for name, y in (("left_finger", 0.04), ("right_finger", -0.04)):
        finger = root.find(f".//body[@name='{name}']")
        finger.set("pos", _vec([0, y, 0.0584]))
        for joint in list(finger.findall("joint")):
            finger.remove(joint)
    for name in ("tendon", "equality", "keyframe"):
        element = root.find(name)
        if element is not None:
            root.remove(element)
    actuator = root.find("actuator")
    actuator.clear()
    for i, limit in enumerate((87, 87, 87, 87, 12, 12, 12), 1):
        ET.SubElement(actuator, "motor", name=f"actuator{i}", joint=f"joint{i}", gear="1", ctrllimited="true", ctrlrange=f"{-limit} {limit}", forcelimited="true", forcerange=f"{-limit} {limit}")

    # Mesh vertices are in local coordinates; the shaft meets the frustum base.
    n = 32
    vertices = []
    for z, r in ((0, radius), (chamfer, radius - chamfer)):
        for i in range(n):
            angle = 2 * math.pi * i / n
            vertices.extend((r * math.cos(angle), r * math.sin(angle), z))
    faces = []
    for i in range(1, n - 1):
        faces.extend((0, i + 1, i, n, n + i, n + i + 1))
    for i in range(n):
        j = (i + 1) % n
        faces.extend((i, j, n + j, i, n + j, n + i))
    ET.SubElement(root.find("asset"), "mesh", name="peg_chamfer_mesh", vertex=_vec(vertices), face=" ".join(str(v) for v in faces))
    hand = root.find(".//body[@name='hand']")
    peg_body = ET.SubElement(hand, "body", name="peg", pos=_vec([0, 0, mount_offset]))
    ET.SubElement(peg_body, "site", name="peg_mount", pos="0 0 0", size="0.004", rgba="1 0 0 1")
    ET.SubElement(peg_body, "site", name="peg_tip", pos=_vec([0, 0, length]), size="0.002", rgba="1 0.4 0 1")
    # A positive-format solref with the timestep safety clamp (2*dt) is stable,
    # but does not by itself guarantee <0.05 mm under every applied load.
    solref = _get(config, "solref", [0.002, 1], *physics_sections)
    solimp = _get(config, "solimp", [0.99, 0.999, 0.0001], *physics_sections)
    contact = dict(friction=_vec(friction), solref=_vec(solref), solimp=_vec(solimp), condim="4", rgba="0.7 0.7 0.75 1")
    shaft_len = length - chamfer
    ET.SubElement(peg_body, "geom", name="peg_shaft", type="cylinder", size=_vec([radius, shaft_len / 2]), pos=_vec([0, 0, shaft_len / 2]), mass="0.09", **contact)
    ET.SubElement(peg_body, "geom", name="peg_chamfer", type="mesh", mesh="peg_chamfer_mesh", pos=_vec([0, 0, shaft_len]), mass="0.001", **contact)

    world = root.find("worldbody")
    hole_body = ET.SubElement(world, "body", name="hole", pos=_vec(position), xyaxes=_vec(hole_xyaxes))
    ET.SubElement(hole_body, "site", name="hole_surface", pos="0 0 0", size="0.002", rgba="0 1 0 1")
    ET.SubElement(hole_body, "site", name="hole_bottom", pos=_vec([0, 0, -depth]), size="0.002", rgba="0 0 1 1")
    inner = radius + clearance
    half_t = wall_thickness / 2
    tangential_half = (inner + wall_thickness) * math.tan(math.pi / WALL_COUNT)
    for i in range(WALL_COUNT):
        angle = 2 * math.pi * i / WALL_COUNT
        center = inner + half_t
        ET.SubElement(hole_body, "geom", name=f"hole_wall_{i:02d}", type="box", pos=_vec([center * math.cos(angle), center * math.sin(angle), -depth / 2]), euler=_vec([0, 0, angle]), size=_vec([half_t, tangential_half, depth / 2]), **contact)
    if bool(hole.get("bottom_stop", _get(config, "bottom_stop", True, *hole_sections))):
        ET.SubElement(hole_body, "geom", name="hole_stop", type="cylinder", pos=_vec([0, 0, -depth - 0.0025]), size=_vec([inner + wall_thickness, 0.0025]), **contact)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def generate_scene(config: dict | None = None, output_path: str | Path | None = None) -> Path:
    path = Path(output_path or DEFAULT_SCENE).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scene_xml(config, path), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="optional YAML config")
    parser.add_argument("--output", type=Path, default=DEFAULT_SCENE)
    args = parser.parse_args()
    config = {}
    if args.config:
        import yaml
        config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    print(generate_scene(config, args.output))


if __name__ == "__main__":
    main()