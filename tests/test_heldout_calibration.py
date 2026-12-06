import hashlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/perception"))
import heldout_calibration as heldout


class HeldoutCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.images = ["test/images/train/a.jpg", "test/images/valid/b.jpg"]
        self.names = ["DN_bleach", "hand_wash", "low_iron"]
        self.groups = dict(zip(self.images, ["g1", "g2"]))
        self.truth = np.array([[2, 0, 0], [0, 1, 0]])
        self.counts = np.array([[0, 0, 1], [2, 0, 0]])
        self.scores = np.array([[0, 0, .1], [.6, 0, 0]])
        self.models = {"DN_bleach": {"method": "prevalence"}, "hand_wash": {"method": "raw"}}
        self.application = [
            dict(image_id=image, class_name=name, score=self.scores[i, c],
                 has_detection=int(self.counts[i, c] > 0), method=self.models[name]['method'],
                 probability=.4 if c == 0 else self.scores[i, c])
            for i, image in enumerate(self.images) for c, name in enumerate(self.names[:2])]

    def join(self):
        return list(heldout.image_class_rows(self.images, self.groups, self.names, self.truth,
                                              self.counts, self.scores, self.models, self.application))

    def test_complete_table_and_raw_semantics(self):
        rows = self.join()
        self.assertEqual(len(rows), 6)
        self.assertEqual((rows[0]['has_detection'], rows[0]['y'], rows[0]['selected_score']), (0, 1, .4))
        self.assertEqual(rows[0]['score_type'], 'calibrated_probability')
        self.assertEqual((rows[1]['score_type'], rows[1]['tier']), ('raw_confidence', 'secondary'))
        self.assertEqual((rows[2]['tier'], rows[2]['selected_score']), ('exploratory', .1))

    def test_application_missing_duplicate_and_conflicting_keys(self):
        for rows in [self.application[:-1], self.application + self.application[:1],
                     [{**self.application[0], 'has_detection': 1}, *self.application[1:]]]:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    list(heldout.image_class_rows(self.images, self.groups, self.names, self.truth, self.counts,
                                                  self.scores, self.models, rows))

    def test_missing_subgroup_and_exploratory_support_only(self):
        tables = heldout.summarize(self.join())
        missing = next(r for r in tables['class_metrics'] if r['class_name'] == 'DN_bleach'
                       and r['stratum'] == 'missing' and r['series'] == 'selected')
        self.assertEqual((missing['images'], missing['positives'], missing['groups']), (1, 1, 1))
        self.assertAlmostEqual(missing['brier'], .36)
        self.assertAlmostEqual(missing['presence_ap'], 1)
        self.assertEqual({r['class_name'] for r in tables['class_metrics']}, set(self.names[:2]))
        self.assertEqual({r['class_name'] for r in tables['class_support']}, set(self.names))

    def test_test_prefixed_export_matches_validation_feature_definition(self):
        from dataset_utils import Box
        from detection_analysis import export_records
        from validation_diagnostics import verify_export

        box = Box(0, .5, .5, .2, .2)
        records = [
            dict(image_id=self.images[0], ground_truth=[box], predictions=[]),
            dict(image_id=self.images[1], ground_truth=[], predictions=[
                dict(box=box, confidence=.25), dict(box=box, confidence=.75)])]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            summary = export_records(records, self.names, directory, split='test')
            meta = dict(arguments=dict(conf=.001, match_iou=.5, high_conf=.8, low_conf=.3, max_det=1000),
                        max_det_reached_images=[], summary_counts={k: summary[k] for k in ('tp', 'fp', 'fn')})
            images, truth, counts, raw, _, _ = verify_export(directory, self.groups, self.names, meta, prefix='test')
            self.assertEqual(images, self.images)
            np.testing.assert_array_equal(truth[:, 0], [1, 0])
            np.testing.assert_array_equal(counts[:, 0], [0, 2])
            np.testing.assert_array_equal(raw[:, 0], [0, .75])

    def test_frozen_label_bytes_and_presence_checked_by_clean_path(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'labels.zip'
            labels = []
            with zipfile.ZipFile(archive, 'w') as stream:
                for image, content in zip(self.images, [b'0 .5 .5 .2 .2\n' * 2, b'1 .5 .5 .2 .2\n']):
                    path = str(Path(image.replace('/images/', '/labels/', 1)).with_suffix('.txt'))
                    labels.append(dict(path=path, split='test', sha256=hashlib.sha256(content).hexdigest()))
                    stream.writestr(path, content)
            heldout.check_annotations(archive, labels, self.images, self.truth)
            with self.assertRaises(ValueError):
                heldout.check_annotations(archive, labels, self.images, self.truth[::-1])
            labels[0]['sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                heldout.check_annotations(archive, labels, self.images, self.truth)
