from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "planning"))


class PaperReproductionTests(unittest.TestCase):
    def test_table_2_transcription(self):
        from paper_reproduction import MATERIALS, material_compatible

        # Independent row-by-row transcription of the upper triangle, in source order.
        expected = ("XYYYYXX", "XXXXXY", "XXYYY", "XYYY", "XYY", "YY", "Y", "")
        for i, (material, row) in enumerate(zip(MATERIALS, expected, strict=True)):
            self.assertTrue(material_compatible(material, material))
            for other, symbol in zip(MATERIALS[i + 1:], row, strict=True):
                self.assertEqual(material_compatible(material, other), symbol == "Y")
                self.assertEqual(material_compatible(other, material), symbol == "Y")
        with self.assertRaises(ValueError):
            material_compatible("unobserved_material", "cotton")

    def test_exact_coloring_and_published_examples(self):
        from paper_reproduction import MATERIALS, canonical_colorings, material_compatible

        self.assertEqual(canonical_colorings(3), [])
        plans = canonical_colorings(4)
        self.assertEqual(len(set(plans)), 36)
        self.assertEqual(len(plans), 36)
        self.assertEqual(plans[0], (1, 2, 1, 3, 4, 1, 3, 2))
        self.assertIn((1, 2, 3, 1, 4, 1, 4, 4), plans)  # Table 7, bucket IDs normalized.
        for plan in plans:
            for i, j in combinations(range(8), 2):
                if plan[i] == plan[j]:
                    self.assertTrue(material_compatible(MATERIALS[i], MATERIALS[j]))


if __name__ == "__main__":
    unittest.main()
