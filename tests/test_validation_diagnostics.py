import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/perception"))
import validation_diagnostics as diag


def write_table(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.out = self.directory / "diagnostics"
        self.manifest = self.directory / "clean_split_manifest.csv"
        self.ids = [f"val/images/test/img{i}.jpg" for i in range(4)]
        a, b, c, d = self.ids
        write_table(self.manifest, "clean_split,clean_image_path,allocation_group_id",
                    [["val", image.replace("val/", "valid/", 1), group]
                     for image, group in zip(self.ids, ["g1", "g1", "g2", "g3"])]
                    + [["test", "test/images/train/x.jpg", "g4"]])
        self.names = ["alpha", "empty"]
        self.metadata = dict(checkpoint_sha256=diag.OFFICIAL_CHECKPOINT, split="val",
                             export_complete=True, images=4, class_names=self.names, freeze_sha256=diag.BASELINE_FREEZE_SHA256,
                             summary_counts={"tp": 1, "fp": 2, "fn": 2},
                             arguments=dict(match_iou=.5, high_conf=.8, low_conf=.3, conf=.001,
                                            nms_iou=.7, max_det=1000, imgsz=640, batch=1, seed=42), max_det_reached_images=[])
        self.metadata_path = self.directory / "validation_prediction_metadata.json"
        self.metadata_path.write_text(json.dumps(self.metadata))
        coords = ",x_center,y_center,width,height"
        box = [.5, .5, .2, .2]
        self.table("ground_truth", "image_id,gt_id,true_class_id,true_class_name" + coords,
                   [[a, 0, 0, "alpha", *box], [a, 1, 0, "alpha", *box], [c, 0, 0, "alpha", *box]])
        self.table("predictions", "image_id,prediction_id,predicted_class_id,predicted_class_name,confidence" + coords,
                   [[a, 0, 0, "alpha", .8, *box], [a, 1, 0, "alpha", .3, *box], [b, 0, 0, "alpha", .8, *box]])
        self.match_header = "image_id,prediction_id,gt_id,status,reason,predicted_class_id,true_class_id,confidence,iou"
        self.matches = [[a, 0, 0, "tp", "class_and_iou_match", 0, 0, .8, 1],
                        [a, 1, "", "fp", "localization_or_background", 0, "", .3, .2],
                        [a, "", 1, "fn", "unmatched_ground_truth", "", 0, "", ""],
                        [b, 0, "", "fp", "localization_or_background", 0, "", .8, 0],
                        [c, "", 0, "fn", "unmatched_ground_truth", "", 0, "", ""]]
        self.table("detection_matches", self.match_header, self.matches)
        self.score_rows = [[a, .8, 0], [b, .8, 0], [c, 0, 0], [d, 0, 0]]
        self.table("symbol_scores", "image_id,alpha,empty", self.score_rows)
        self.image_rows = [[a, 2, 2, 1, 1, 1], [b, 0, 1, 0, 1, 0],
                           [c, 1, 0, 0, 0, 1], [d, 0, 0, 0, 0, 0]]
        self.image_header = "image_id,ground_truth_count,prediction_count,tp,fp,fn"
        self.table("image_manifest", self.image_header, self.image_rows)

    def table(self, name, header, rows):
        write_table(self.directory / f"validation_{name}.csv", header, rows)

    def run_synthetic(self):
        with patch.object(diag, "FROZEN_MANIFEST_SHA256", diag.sha256_file(self.manifest)), \
             patch.object(diag, "VALIDATION_IMAGES", 4), patch.object(diag, "official_classes", return_value=self.names):
            diag.run(self.directory, self.manifest, self.out)

    def test_ties_missing_detections_and_group_support(self):
        self.run_synthetic()
        pairs = read_table(self.out / "validation_image_class.csv")
        self.assertEqual(len(pairs), 8)
        self.assertEqual([(r["y"], r["retained_detection_count"], r["has_detection"], r["allocation_group_id"])
                          for r in pairs if r["class_name"] == "alpha"],
                         [("1", "2", "1", "g1"), ("0", "1", "1", "g1"),
                          ("1", "0", "0", "g2"), ("0", "0", "0", "g3")])
        rows = read_table(self.out / "class_metrics.csv")
        alpha, empty = rows
        self.assertAlmostEqual(float(alpha["presence_ap"]), .5)
        self.assertAlmostEqual(float(alpha["mean_score"]), .4)
        self.assertEqual(alpha["high_score_absent_images"], "1")
        self.assertAlmostEqual(float(alpha["brier"]), .42)
        self.assertAlmostEqual(float(alpha["ece"]), .4)
        self.assertEqual((alpha["positive_groups"], alpha["negative_groups"]), ("2", "2"))
        self.assertEqual((alpha["tp"], alpha["fp"], alpha["fn"], alpha["high_confidence_fp"]),
                         ("1", "2", "2", "1"))
        self.assertEqual(empty["presence_ap"], "")
        curve = [r for r in read_table(self.out / "presence_pr.csv") if r["class_name"] == "alpha"]
        self.assertEqual([(float(r["threshold"]), float(r["recall"])) for r in curve], [(.8, .5), (0., 1.)])
        for filename in ["findings.md", "diagnostics_metadata.json", "figures/reliability.png",
                         "figures/presence_pr.png", "object_errors.csv", "reliability_bins.csv"]:
            self.assertGreater((self.out / filename).stat().st_size, 0)

    def test_invalid_provenance(self):
        for key, value in [("split", "test"), ("export_complete", False), ("checkpoint_sha256", "wrong"), ("freeze_sha256", "wrong")]:
            with self.subTest(key=key):
                self.metadata_path.write_text(json.dumps({**self.metadata, key: value}))
                with self.assertRaises(ValueError):
                    self.run_synthetic()
                self.assertFalse(self.out.exists())

    def test_inconsistent_max_score_fails(self):
        self.score_rows[0][1] = .7
        self.table("symbol_scores", "image_id,alpha,empty", self.score_rows)
        with self.assertRaisesRegex(ValueError, "score"):
            self.run_synthetic()

    def test_duplicate_match_fails(self):
        self.matches[2][2] = 0
        self.table("detection_matches", self.match_header, self.matches)
        with self.assertRaises(ValueError):
            self.run_synthetic()

    def test_duplicate_score_image_fails(self):
        self.score_rows[-1][0] = self.ids[0]
        self.table("symbol_scores", "image_id,alpha,empty", self.score_rows)
        with self.assertRaises(ValueError):
            self.run_synthetic()

    def test_foreign_image_fails(self):
        self.image_rows[-1][0] = "test/images/test/img3.jpg"
        self.table("image_manifest", self.image_header, self.image_rows)
        with self.assertRaises(ValueError):
            self.run_synthetic()

    def test_wrong_counts_fail(self):
        self.image_rows[0][1] = 1
        self.table("image_manifest", self.image_header, self.image_rows)
        with self.assertRaises(ValueError):
            self.run_synthetic()

    def test_production_rejects_unfrozen_manifest(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            diag.run(self.directory, self.manifest, self.out)


if __name__ == "__main__":
    unittest.main()
