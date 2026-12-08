import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
from planning import garment_planner as planner


def item(name, material="cotton", color="light"):
    scores = dict.fromkeys(planner.CARE_CLASSES, 0.5)
    return planner.Garment(name, material, color, 50, False, scores, scores, {"hand_wash"})


class FixedProgramTests(unittest.TestCase):
    def test_control_reuses_exact_review_ids_and_solver_tie_break(self):
        from planning.fixed_program_ablation import fixed_plan
        garments = [item(str(i)) for i in range(9)]
        reviewed = {"8": "no_wash_evidence"}
        plan = fixed_plan(garments[::-1], reviewed)
        self.assertEqual(plan.deferred, reviewed)
        self.assertEqual([load.garment_ids for load in plan.loads],
                         [("0", "1"), ("2", "3", "4", "5", "6", "7")])
        self.assertTrue(all(load.program == planner.Program(30, False) for load in plan.loads))

    def test_control_respects_color_material_and_all_review_basket(self):
        from planning.fixed_program_ablation import fixed_plan
        garments = [item("b", "silk"), item("c", color="dark"), item("a")]
        self.assertEqual(len(fixed_plan(garments, {}).loads), 3)
        self.assertEqual(fixed_plan(garments, {g.garment_id: "review" for g in garments}).loads, [])

    @unittest.skipUnless((REPO.parent / "final_experiment/planning").is_dir(), "release data unavailable")
    def test_release_audit_and_five_method_denominators(self):
        from planning.fixed_program_ablation import run
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "ablation"
            run(REPO.parent / "final_experiment", out)
            with (out / "comparison.csv").open() as f:
                rows = {r["method"]: r for r in csv.DictReader(f)}
            self.assertEqual(set(rows), {"fixed", "calibrated", "raw", "hard", "oracle"})
            self.assertEqual([int(rows["fixed"][k]) for k in ("presented", "washed", "safe", "unsafe", "deferred", "loads")],
                             [2427, 1710, 1539, 171, 717, 947])
            self.assertEqual(rows["fixed"]["preference_cost"], rows["calibrated"]["preference_cost"])
            self.assertEqual(json.loads((out / "audit.json").read_text())["fixed_calibrated_partition_differences"], 0)
            with (out / "program_use.csv").open() as f:
                usage = [r for r in csv.DictReader(f) if r["method"] == "raw"]
            self.assertEqual(sum(int(r["loads"]) for r in usage if r["bleach"] == "1"), 8)
            self.assertEqual(sum(int(r["washed"]) for r in usage if r["bleach"] == "1"), 9)


if __name__ == "__main__":
    unittest.main()
