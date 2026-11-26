"""Scoring rules (src/metrics.py) against values worked out by hand."""
import unittest

import numpy as np

import helpers  # noqa: F401  (puts src/ on the path)
import metrics as M

HOME, DRAW, AWAY = 0, 1, 2


class RankedProbabilityScore(unittest.TestCase):
    def test_perfect_forecast_scores_zero(self):
        p = np.eye(3)
        self.assertTrue(np.allclose(M.rps_per_match([0, 1, 2], p), 0.0))

    def test_hand_computed_values(self):
        uniform = np.full((3, 3), 1 / 3)
        # home: ((1/3-1)^2 + (2/3-1)^2) / 2 = 5/18 ; draw: ((1/3)^2 + (1/3)^2) / 2 = 1/9
        self.assertTrue(np.allclose(M.rps_per_match([HOME, DRAW, AWAY], uniform), [5 / 18, 1 / 9, 5 / 18]))
        # certain home win, result away: both cumulative gaps are 1 -> RPS 1 (the worst possible)
        self.assertAlmostEqual(M.rps_per_match([AWAY], np.array([[1.0, 0, 0]]))[0], 1.0)

    def test_respects_the_order_of_outcomes(self):
        # result home win: a forecast of a draw is "less wrong" than a forecast of an away win
        near = M.rps_per_match([HOME], np.array([[0, 1.0, 0]]))[0]
        far = M.rps_per_match([HOME], np.array([[0, 0, 1.0]]))[0]
        self.assertLess(near, far)


class OtherScores(unittest.TestCase):
    def test_brier_range(self):
        self.assertAlmostEqual(M.brier_per_match([HOME], np.array([[1.0, 0, 0]]))[0], 0.0)
        self.assertAlmostEqual(M.brier_per_match([HOME], np.array([[0, 0, 1.0]]))[0], 2.0)

    def test_log_loss_and_clipping(self):
        self.assertAlmostEqual(M.log_loss_per_match([DRAW], np.array([[0.2, 0.5, 0.3]]))[0], -np.log(0.5))
        # a zero probability on the result is clipped, not infinite
        self.assertTrue(np.isfinite(M.log_loss_per_match([AWAY], np.array([[0.5, 0.5, 0.0]]))[0]))

    def test_calibration_error_is_zero_when_frequencies_match(self):
        p = np.tile([0.5, 0.25, 0.25], (4, 1))
        self.assertAlmostEqual(M.classwise_ece([HOME, HOME, DRAW, AWAY], p), 0.0)

    def test_calibration_error_detects_overconfidence(self):
        p = np.tile([0.9, 0.05, 0.05], (4, 1))
        self.assertGreater(M.classwise_ece([HOME, DRAW, AWAY, AWAY], p), 0.3)

    def test_summarise_keys_and_accuracy(self):
        s = M.summarise(np.array([0, 2]), np.array([[0.6, 0.3, 0.1], [0.5, 0.2, 0.3]]))
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["accuracy"], 0.5)
        for key in ("rps", "log_loss", "brier", "ece", "draw_share_predicted"):
            self.assertIn(key, s)


class Bootstrap(unittest.TestCase):
    def test_interval_contains_the_mean(self):
        x = np.random.default_rng(0).normal(0.2, 0.05, 500)
        lo, hi = M.bootstrap_ci(x, n_boot=500, seed=0)
        self.assertLess(lo, x.mean())
        self.assertGreater(hi, x.mean())

    def test_constant_values_give_a_zero_width_interval(self):
        lo, hi = M.bootstrap_ci(np.full(50, 0.3), n_boot=200)
        self.assertAlmostEqual(lo, 0.3)
        self.assertAlmostEqual(hi, 0.3)

    def test_repeatable_with_the_same_seed(self):
        x = np.arange(100.0)
        self.assertEqual(M.bootstrap_ci(x, 300, seed=7), M.bootstrap_ci(x, 300, seed=7))


if __name__ == "__main__":
    unittest.main()
