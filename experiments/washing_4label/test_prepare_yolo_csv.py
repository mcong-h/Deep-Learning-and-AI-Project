"""Synthetic unit test: nested images and labels must match by relative path."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "prepare_yolo_csv", Path(__file__).with_name("prepare_yolo_csv.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PrepareYoloTests(unittest.TestCase):
    def test_nested_structure_and_missing_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            (root / "data.yaml").write_text(
                "names: ['30C', '40C', 'hand_wash', 'DN_wash', 'iron_low']\n")
            for split in ("train", "valid", "test"):
                (root / split / "images" / "nested").mkdir(parents=True)
                (root / split / "labels" / "nested").mkdir(parents=True)
                (root / split / "images" / "nested" / "a.jpg").write_bytes(b"placeholder")
                (root / split / "labels" / "nested" / "a.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n4 0.5 0.5 0.2 0.2\n")
            # An unannotated training image must be skipped, never all-negative.
            (root / "train" / "images" / "nested" / "b.jpg").write_bytes(b"placeholder")
            summary = module.convert(root, Path(tmp) / "processed")
            self.assertEqual(summary["train"]["rows_written"], 1)
            self.assertEqual(summary["train"]["missing_annotations"], 1)
            contents = (Path(tmp) / "processed" / "train_split.csv").read_text()
            self.assertIn("image_path,30C,40C,hand_wash,DN_wash,out_of_scope", contents)
            self.assertIn(",1,0,0,0,1", contents)


if __name__ == "__main__":
    unittest.main()
