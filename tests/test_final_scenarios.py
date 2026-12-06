import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/planning'))
from final_scenarios import assign_metadata, baskets, panel_members


class ScenarioTests(unittest.TestCase):
    def test_panels_isolate_groups_and_repeats_cover_each_image(self):
        groups = {f'id{j}-{i}': f'g{j}' for j in range(15) for i in range(j+2)}
        panels = panel_members(groups)
        self.assertEqual(len(panels), 8)
        self.assertEqual(sum(len(set(groups[i] for i in ids)) for ids in panels), 15)
        for seed in (104729, 104743):
            cases = list(baskets(panels, seed))
            self.assertEqual(sorted(i for _, _, ids in cases for i in ids), sorted(groups))
            self.assertTrue(all(1 <= len(ids) <= 12 for _, _, ids in cases))
            self.assertEqual(cases, list(baskets(panel_members(dict(reversed(list(groups.items())))), seed)))

    def test_simulated_metadata_are_stable_and_bleach_preference_is_white_only(self):
        for i in range(100):
            a = assign_metadata(str(i), ['wool', 'cotton'])
            self.assertEqual(a, assign_metadata(str(i), ['cotton', 'wool']))
            self.assertFalse(a['prefer_bleach'] and a['color'] != 'white')

    def test_review_stays_in_intake_and_empty_load_rate_is_undefined(self):
        import math
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
        from planning.final_experiment import COUNT_FIELDS
        from planning.report_final import ratios
        count = dict.fromkeys(COUNT_FIELDS, 0)
        count.update(presented=12, deferred=12, unsafe_or_deferred=12, baskets=1)
        values = ratios(np.array([count[k] for k in COUNT_FIELDS]))
        self.assertEqual(values['manual_review_pct'], 100)
        self.assertEqual(values['safe_completion_pct'], 0)
        self.assertTrue(math.isnan(values['unsafe_load_pct']))
        self.assertEqual(values['unsafe_or_deferred_pct'], 100)
