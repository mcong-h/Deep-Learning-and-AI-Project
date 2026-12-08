import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/perception"))
import calibration_report as report


class CalibrationReportTests(unittest.TestCase):
    def test_endpoint_clip_only_for_log_loss_and_tied_pr(self):
        y = np.array([1, 0, 1, 0])
        p = np.array([0., 0., 1., 1.])
        metrics, bins, curve = report.evaluate(y, p)
        self.assertAlmostEqual(metrics["brier"], .5)
        self.assertAlmostEqual(metrics["log_loss"], -(.5 * np.log(1e-6) + .5 * np.log1p(-1e-6)))
        self.assertAlmostEqual(metrics["ece"], .5)
        self.assertAlmostEqual(metrics["presence_ap"], .5)
        self.assertEqual([r["count"] for r in bins], [2] + [0] * 8 + [2])
        self.assertEqual([r["predicted_positive"] for r in curve], [2, 4])

    def test_no_observations_or_no_positives(self):
        metrics, bins, curve = report.evaluate(np.array([], int), np.array([]))
        self.assertIsNone(metrics["brier"])
        self.assertTrue(all(r["count"] == 0 for r in bins))
        self.assertEqual(curve, [])
        metrics, _, _ = report.evaluate(np.zeros(3, int), np.array([0., .1, .2]))
        self.assertIsNone(metrics["presence_ap"])

    def test_group_totals_follow_resampled_cluster_sizes_and_identical_deltas(self):
        groups = np.array([0, 0, 1])
        mask = np.ones(3, bool)
        multipliers = np.array([[2, 0], [1, 1], [0, 2]])
        values = np.array([0., 1., 0.])
        draws = report.resampled_means(groups, multipliers, mask, values)
        np.testing.assert_allclose(draws, [.5, 1/3, 0.])
        subset = report.resampled_means(groups, multipliers, groups == 0, values)
        np.testing.assert_allclose(subset, [.5, .5, np.nan], equal_nan=True)
        self.assertTrue((draws - draws == 0).all())

    def test_bootstrap_reproducibility(self):
        weights = report.cluster_multiplicities(4, 20, seed=17)
        np.testing.assert_array_equal(weights, report.cluster_multiplicities(4, 20, seed=17))
        np.testing.assert_array_equal(weights.sum(axis=1), np.full(20, 4))

    def test_report_rejects_group_in_multiple_outer_folds(self):
        import tempfile
        from dataset_utils import write_csv

        row = dict(image_id="val/example1", allocation_group_id="source", outer_fold=0, class_name="30C",
                   tier="primary", y=1, score=.5, has_detection=1, method="raw", probability=.5)
        with tempfile.TemporaryDirectory() as tmp:
            oof = Path(tmp) / "validation_calibrated_oof.csv"
            write_csv(oof, [row, dict(row, image_id="val/example2", outer_fold=1)], list(row))
            with self.assertRaisesRegex(ValueError, "crosses folds"):
                report.read_oof(oof, {"30C": {"selected_method": "raw"}})
