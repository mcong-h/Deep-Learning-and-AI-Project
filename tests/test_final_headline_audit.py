import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code/evaluation'))
from audit_final_headlines import presence_metrics


class HeadlineAuditTests(unittest.TestCase):
    def test_constant_score_ap_counts_ties_together(self):
        metrics = presence_metrics([0, 1, 0, 0], [.89] * 4)
        self.assertAlmostEqual(metrics['presence_ap'], .25)
        self.assertAlmostEqual(metrics['ece'], .64)

    def test_zero_missing_score_and_one_boundary_are_retained(self):
        metrics = presence_metrics([1, 0], [0., 1.])
        self.assertAlmostEqual(metrics['brier'], 1.)
        self.assertAlmostEqual(metrics['ece'], 1.)
        self.assertAlmostEqual(metrics['presence_ap'], .5)
        self.assertGreater(metrics['log_loss'], 13)
