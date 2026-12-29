"""Physics-level smoke tests against the actual installed Menagerie Panda.

Run from the project directory with ``python -m unittest env.test_peg_in_hole_env``.
Run assets/setup_menagerie.py first. These tests are not a substitute for the
required dynamic jamming, skill-graph, and optimizer verification experiments.
"""
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from adaptive_peg_in_hole.env.peg_in_hole_env import PegInHoleEnv
from adaptive_peg_in_hole.assets.generate_scene import generate_scene


class PandaSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PegInHoleEnv({"scene": {"radial_clearance": 0.0001}})

    def test_actual_scene_and_actuators(self):
        env = self.env
        self.assertEqual((env.model.nq, env.model.nv, env.model.nu), (7, 7, 7))
        np.testing.assert_array_equal(env.model.actuator_biastype, 0)
        np.testing.assert_allclose(env.model.actuator_gainprm[:, 0], 1)
        self.assertEqual(len([n for n in range(env.model.ngeom) if (mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, n) or "").startswith("hole_wall_")]), 32)
        wall = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "hole_wall_00")
        self.assertAlmostEqual(env.model.geom_pos[wall, 0] - env.model.geom_size[wall, 0], 0.0101)
        with tempfile.TemporaryDirectory() as directory:
            path = generate_scene({"scene": {"radial_clearance": 0.0001}}, Path(directory) / "scene.xml")
            model = mujoco.MjModel.from_xml_path(str(path))
            self.assertEqual(model.nu, 7)

    def test_observation_step_and_seed(self):
        env = self.env
        obs = env.reset(seed=7)
        self.assertEqual(set(obs), {"position", "rotation", "velocity", "q", "dq", "wrench", "time", "tip_position"})
        np.testing.assert_allclose(obs["rotation"].T @ obs["rotation"], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(obs["tip_position"] - obs["position"], obs["rotation"] @ [0, 0, 0.06], atol=1e-12)
        out = env.step(np.array([100, -100, 0, 0, 20, -20, 0]))
        np.testing.assert_allclose(env.data.ctrl, [87, -87, 0, 0, 12, -12, 0])
        self.assertAlmostEqual(out["time"], 0.001)
        self.assertTrue(all(np.all(np.isfinite(v)) for v in out.values()))
        with self.assertRaises(ValueError):
            env.step([0] * 6)
        noisy = PegInHoleEnv({"env": {"sensor": {"noise_std": 0.1, "bias_std": 0.3}, "friction_range": [0.2, 0.8]}})
        a = noisy.reset(seed=123)["wrench"]
        self.assertTrue(np.array_equal(a, noisy.observe()["wrench"]))
        b = noisy.reset(seed=123)["wrench"]
        np.testing.assert_array_equal(a, b)
        noisy.close()

    def test_bottom_contact_reaction_is_upward(self):
        # Place the stop just above the stationary initial tip. This verifies
        # wrench frame and sign with real MuJoCo collision forces.
        tip = self.env.reset()["tip_position"]
        env = PegInHoleEnv({"scene": {"hole_position": [tip[0], tip[1], tip[2] + 0.035 + 0.0002]}})
        self.assertGreater(env.data.ncon, 0)
        self.assertGreater(env.observe()["wrench"][2], 0)
        env.close()

    def test_tilted_hole_and_peg_geometry(self):
        angle = 0.15
        c, s = np.cos(angle), np.sin(angle)
        # Hole task-frame +Z points into the hole, tilted towards world +X.
        rotation = np.array([[c, 0, s], [0, -1, 0], [s, 0, -c]])
        q = PegInHoleEnv.DEFAULT_Q.copy()
        q[5] -= angle
        env = PegInHoleEnv({"scene": {"hole": {"rotation": rotation.tolist()}}, "env": {"initial_q": q.tolist()}, "physics": {"timestep": 0.0005}})
        np.testing.assert_allclose(env.hole_bottom_position - env.hole_position, rotation[:, 2] * 0.035, atol=1e-10)
        obs = env.observe()
        self.assertGreater(abs(obs["rotation"][0, 2]), 0.1)
        np.testing.assert_allclose(obs["tip_position"] - obs["position"], obs["rotation"] @ [0, 0, 0.06], atol=1e-10)
        self.assertEqual(env.substeps, 2)
        self.assertAlmostEqual(env.step(np.zeros(7))["time"], 0.001)
        env.close()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()


if __name__ == "__main__":
    unittest.main()