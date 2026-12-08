import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from planning.garment_planner import (
    CARE_CLASSES, Garment, Program, plan_basket, preference_cost, program_cost,
    select_config, violation_symbols,
)


def garment(i="g", **kwargs):
    scores = dict.fromkeys(CARE_CLASSES, 0.01)
    defaults = dict(material="cotton", color="white", preferred_temp=40,
                    prefer_bleach=False, raw=scores, calibrated=scores,
                    truth=frozenset())
    return Garment(i, **(defaults | kwargs))


CONFIG = dict(hard_thresholds=dict.fromkeys(CARE_CLASSES, 0.5),
              selective_margins=dict.fromkeys(CARE_CLASSES, 0.04),
              prevalence=dict.fromkeys(CARE_CLASSES, 0.2),
              main_tolerance=0.4)


class PlannerTests(unittest.TestCase):
    def test_program_semantics(self):
        truth = {"30C", "40C", "DN_bleach", "DN_dry", "iron_low"}
        self.assertEqual(violation_symbols(truth, Program(30, False)), ())
        self.assertEqual(set(violation_symbols(truth, Program(50, True))),
                         {"30C", "40C", "DN_bleach"})
        self.assertEqual(set(violation_symbols({"DN_wash", "hand_wash"}, Program(30, False))),
                         {"DN_wash", "hand_wash"})

    def test_reports_excluded_and_packs_colder_common_setting(self):
        basket = [garment("a", truth={"30C"}), garment("b", truth={"40C"}),
                  garment("c", truth={"DN_wash"}), garment("d", truth={"hand_wash"})]
        plan = plan_basket(basket, "oracle", CONFIG)
        self.assertEqual(set(plan.deferred), {"c", "d"})
        self.assertEqual([load.garment_ids for load in plan.loads], [("a", "b")])
        self.assertEqual(plan.loads[0].program, Program(30, False))

    def test_unknown_label_requires_review(self):
        g = garment(raw=dict.fromkeys(CARE_CLASSES, 0))
        for method in ("hard", "selective", "raw", "calibrated"):
            self.assertEqual(set(plan_basket([g], method, CONFIG).deferred), {"g"})

    def test_threshold_bounds_and_selectivity(self):
        g = garment()
        near = dataclasses.replace(g, raw=g.raw | {"DN_wash": 0.48})
        self.assertTrue(plan_basket([near], "hard", CONFIG).loads)
        self.assertTrue(plan_basket([near], "selective", CONFIG).deferred)
        wash = dataclasses.replace(g, raw=g.raw | {"DN_wash": 0.5})
        self.assertTrue(plan_basket([wash], "hard", CONFIG).deferred)

    def test_prevalence_uses_no_image_information(self):
        a = garment()
        b = dataclasses.replace(a, truth={"DN_wash"}, raw=dict.fromkeys(CARE_CLASSES, 0),
                                calibrated=dict.fromkeys(CARE_CLASSES, 1))
        self.assertEqual(plan_basket([a], "prevalence", CONFIG), plan_basket([b], "prevalence", CONFIG))
        self.assertTrue(plan_basket([b], "prevalence", CONFIG).loads)

    def test_nonoracle_never_uses_truth(self):
        a = garment()
        b = dataclasses.replace(a, truth={"DN_wash", "30C", "DN_bleach"})
        for method in ("hard", "selective", "raw", "calibrated", "prevalence"):
            self.assertEqual(plan_basket([a], method, CONFIG), plan_basket([b], method, CONFIG))

    def test_raw_vs_calibrated_marginals_and_capacity(self):
        g = garment(preferred_temp=50)
        g = dataclasses.replace(g, calibrated=g.calibrated | {"30C": 0.7})
        self.assertEqual(plan_basket([g], "raw", CONFIG).loads[0].program.temp, 50)
        self.assertEqual(plan_basket([g], "calibrated", CONFIG).loads[0].program.temp, 30)
        plan = plan_basket([garment(str(i)) for i in range(8)], "hard", CONFIG)
        self.assertEqual(len(plan.loads), 2)
        self.assertTrue(all(len(load.garment_ids) <= 6 for load in plan.loads))

    def test_cost_can_justify_splitting_for_cleaning(self):
        basket = [garment("a", truth={"30C"}), *(garment(str(i), preferred_temp=50) for i in range(5))]
        plan = plan_basket(basket, "oracle", CONFIG)
        self.assertEqual(len(plan.loads), 2)
        self.assertEqual({p.program.temp for p in plan.loads}, {30, 50})
        self.assertEqual(program_cost(Program(50, True)), 1.28)
        self.assertEqual(preference_cost(garment(preferred_temp=50, prefer_bleach=True), Program(30, False)), 0.65)

    def test_partial_missing_cues_block_heat_and_bleach(self):
        g = garment(preferred_temp=50, prefer_bleach=True)
        g = dataclasses.replace(g, raw=g.raw | {"30C": 0, "40C": 0, "DN_bleach": 0})
        for method in ("hard", "selective", "raw", "calibrated"):
            self.assertEqual(plan_basket([g], method, CONFIG).loads[0].program, Program(30, False))

    def test_only_margins_for_actionable_programs_trigger_review(self):
        g = garment(color="dark")
        g = dataclasses.replace(g, raw=g.raw | {"DN_bleach": 0.49})
        self.assertFalse(plan_basket([g], "selective", CONFIG).deferred)

    def test_never_bleaches_coloured_load_or_mixes_colours(self):
        basket = [garment("a", prefer_bleach=True), garment("b", color="dark")]
        plan = plan_basket(basket, "oracle", CONFIG)
        self.assertEqual(len(plan.loads), 2)
        for load in plan.loads:
            self.assertEqual(load.program.bleach, load.garment_ids == ("a",))

    def test_graph_incompatibility_applies_even_with_shared_program(self):
        plan = plan_basket([garment("a", material="cotton"), garment("b", material="silk"),
                            garment("c", material="cotton_linen")], "oracle", CONFIG)
        self.assertEqual(len(plan.loads), 2)
        self.assertFalse(any({"a", "b"} <= set(load.garment_ids) for load in plan.loads))

    def test_untrusted_input_cannot_be_used_to_reselect_settings(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            select_config(Path(__file__), Path(__file__))

    def test_tolerance_monotonically_expands_machine_eligibility(self):
        g = garment()
        g = dataclasses.replace(g, raw=g.raw | {"DN_wash": 0.19, "hand_wash": 0.11})
        self.assertTrue(plan_basket([g], "raw", CONFIG, tolerance=0.25).deferred)
        self.assertTrue(plan_basket([g], "raw", CONFIG, tolerance=0.40).loads)

    def test_delicate_material_guard_applies_to_oracle_and_prevalence(self):
        g = garment(preferred_temp=50, prefer_bleach=True, material="wool")
        for method in ("oracle", "prevalence"):
            self.assertEqual(plan_basket([g], method, CONFIG).loads[0].program, Program(30, False))

    def test_exact_partition_matches_independent_small_enumeration(self):
        from itertools import product
        from planning.garment_planner import PROGRAMS

        basket = [garment("a", truth={"30C"}), garment("b", preferred_temp=50),
                  garment("c", prefer_bleach=True), garment("d", truth={"DN_bleach"})]
        # Enumerate labelled partitions independently of the production subset recursion.
        best = (float("inf"), None)
        for labels in product(range(4), repeat=4):
            total = 0.0
            for label in set(labels):
                members = [g for g, member_label in zip(basket, labels) if member_label == label]
                options = [program_cost(p) + sum(preference_cost(g, p) for g in members)
                           for p in PROGRAMS if all(not violation_symbols(g.truth, p) for g in members)]
                total += min(options)
            best = min(best, (round(total, 8), len(set(labels))))
        result = plan_basket(basket, "oracle", CONFIG)
        actual = sum(program_cost(load.program) + sum(preference_cost(g, load.program)
                     for g in basket if g.garment_id in load.garment_ids) for load in result.loads)
        self.assertEqual((round(actual, 8), len(result.loads)), best)
