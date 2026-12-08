"""Regression tests for four-label eligibility and grouping behavior."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "planner_core", Path(__file__).with_name("planner_core.py")
)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


class LaundryPlannerTests(unittest.TestCase):
    def test_30_and_40_share_30(self):
        self.assertEqual(planner.allowed_programs({"30C": True, "40C": True}), {30, 40})
        batches = planner.group_candidates([("a", {30}), ("b", {30, 40})], capacity=4)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0]["program_C"], 30)

    def test_hand_and_do_not_wash_are_excluded(self):
        self.assertEqual(planner.allowed_programs({"30C": True, "hand_wash": True}), set())
        self.assertEqual(planner.allowed_programs({"40C": True, "DN_wash": True}), set())

    def test_risk_screening_and_unknown(self):
        valid = {"30C": 0.8, "40C": 0.1, "hand_wash": 0.02, "DN_wash": 0.03}
        self.assertEqual(planner.select_candidate(valid)[0], {30})
        valid["DN_wash"] = 0.4
        self.assertEqual(planner.select_candidate(valid)[0], set())
        del valid["hand_wash"]
        self.assertEqual(planner.select_candidate(valid)[1], "manual-missing-predictions")

    def test_capacity_and_no_duplicates(self):
        batches = planner.group_candidates([(str(i), {30}) for i in range(9)], capacity=4)
        self.assertEqual([len(x["garment_ids"]) for x in batches], [4, 4, 1])
        with self.assertRaises(ValueError):
            planner.group_candidates([("a", {30}), ("a", {30})])
        with self.assertRaises(ValueError):
            planner.group_candidates([("a", set())])


if __name__ == "__main__":
    unittest.main()
