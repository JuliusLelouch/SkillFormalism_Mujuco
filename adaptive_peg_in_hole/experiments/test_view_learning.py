"""Regression tests for the learning viewer; run with unittest and BLAS threads=1."""
from concurrent.futures import Future
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from adaptive_peg_in_hole.experiments import rollout as rollout_module
from adaptive_peg_in_hole.experiments import view_learning as learning
from adaptive_peg_in_hole.experiments.plot_results import load_records
from adaptive_peg_in_hole.optimizers.baselines import CMAESOptimizer
from adaptive_peg_in_hole.params.parameterization import ParameterMapper


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.config = rollout_module.load_config()
        rollout_module.set_duration(self.config, 0.03)
        rollout_module.set_clearance(self.config, 0.0001)
        self.mapper = ParameterMapper(self.config)
        self.seed = rollout_module.trial_seeds(7)[0]
        self.first = self.mapper.map(np.full(self.mapper.dimension, 0.5))

    def test_reused_environment_matches_entire_original_rollout(self):
        session = learning.VisualRollout(self.first, self.seed, stride=7)
        try:
            for value in (0.5, 0.4, 0.5):
                mapped = self.mapper.map(np.full(self.mapper.dimension, value))
                visible = session.run(mapped)
                reference = rollout_module.rollout(mapped, self.seed, 7)
                self.assertEqual(visible, reference)
                self.assertTrue(visible["finite"])
                self.assertGreater(mapped["controller"]["alpha"][0], 0)
                self.assertGreater(mapped["controller"]["beta"][0], 0)
                self.assertEqual(mapped["controller"]["gamma_beta"], [0.0] * 6)
        finally:
            session.close()

    def test_four_results_match_evaluate_trial(self):
        candidate = np.full(self.mapper.dimension, 0.5)
        session = learning.VisualRollout(self.first, self.seed, stride=9)
        try:
            with rollout_module.make_executor(1) as executor:
                result = learning.evaluate_candidate(self.first, rollout_module.trial_seeds(7),
                                                     session, executor, "test", "", 9)
            expected = rollout_module.evaluate_trial(self.config, candidate, 7, trajectory_stride=9)
            self.assertEqual(result, expected)
            self.assertEqual(len(result["rollouts"]), 4)
            self.assertEqual([r["perturbation"]["seed"] for r in result["rollouts"]],
                             rollout_module.trial_seeds(7))
        finally:
            session.close()

    def test_viewer_close_aborts_and_restores_original_functions(self):
        class ClosedViewer:
            def is_running(self):
                return False
        original_env, original_fsm = rollout_module.PegInHoleEnv, rollout_module.PegInHoleFSM
        session = learning.VisualRollout(self.first, self.seed, viewer=ClosedViewer())
        try:
            with self.assertRaises(learning.ViewerClosed):
                session.run(self.first)
            self.assertIs(rollout_module.PegInHoleEnv, original_env)
            self.assertIs(rollout_module.PegInHoleFSM, original_fsm)
        finally:
            session.close()

    def test_rejects_changed_environment(self):
        session = learning.VisualRollout(self.first, self.seed)
        changed = self.mapper.map(np.full(self.mapper.dimension, 0.5))
        changed["env"]["control_dt"] = 0.002
        try:
            with self.assertRaisesRegex(ValueError, "environment configuration"):
                session.run(changed)
        finally:
            session.close()

    def test_real_cma_updates_only_after_population_and_is_seeded(self):
        opt = CMAESOptimizer(self.mapper.dimension, budget=6, seed=7)
        other = CMAESOptimizer(self.mapper.dimension, budget=6, seed=7)
        with mock.patch.object(opt._es, "tell", wraps=opt._es.tell) as tell:
            for i in range(5):
                candidate = opt.ask()
                np.testing.assert_array_equal(candidate, other.ask())
                opt.tell(candidate, float(i), [1., -1., 0.])
                other.tell(candidate, float(i), [1., -1., 0.])
                self.assertEqual(tell.call_count, int(i == 4))
            np.testing.assert_array_equal(opt.ask(), other.ask())

    def test_interruption_never_tells_or_logs_candidate(self):
        class FakeExecutor:
            def submit(self, *args):
                return Future()
            def shutdown(self, **kwargs):
                self.shutdown_options = kwargs
        executor = FakeExecutor()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "interrupted.jsonl"
            with mock.patch.object(learning, "make_executor", return_value=executor), \
                 mock.patch.object(learning.VisualRollout, "run", side_effect=learning.ViewerClosed), \
                 mock.patch.object(CMAESOptimizer, "tell") as tell:
                code = learning.main(["--headless", "--budget", "1", "--duration", "0.03", "--output", str(output)])
            self.assertEqual(code, 130)
            tell.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "")
            self.assertFalse(executor.shutdown_options["wait"])

    def test_headless_log_exclusive_and_plot_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "learning.jsonl"
            args = ["--headless", "--budget", "1", "--duration", "0.03", "--workers", "1", "--output", str(output)]
            self.assertEqual(learning.main(args), 0)
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(record["rollouts"]), 4)
            self.assertEqual(record["trial_id"], 0)
            self.assertEqual(record["cost"], float(np.mean([r["cost"] for r in record["rollouts"]])))
            self.assertEqual(record["best_so_far"], record["cost"])
            self.assertEqual(record["feasible"], all(v <= 0 for v in record["constraints"]))
            self.assertEqual(len(load_records([output])), 1)
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                learning.main(args)
            self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()