import csv
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code' / 'perception'))
from dataset_utils import Box, load_dataset, parse_labels, audit_dataset
from detection_analysis import match_detections, symbol_scores, export_records


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for split in ('train', 'valid', 'test'):
            (self.root / split / 'images').mkdir(parents=True)
            (self.root / split / 'labels').mkdir()
            Image.new('RGB', (64, 64), 'white').save(self.root / split / 'images' / f'source.rf.{split}.png')
            (self.root / split / 'labels' / f'source.rf.{split}.txt').write_text('0 0.5 0.5 0.2 0.2\n')
        self.yaml = self.root / 'data.yaml'
        self.yaml.write_text('train: ../train/images\nval: ../valid/images\ntest: ../test/images\nnc: 2\nnames: [a, b]\n')

    def test_legacy_paths_and_full_class_counts(self):
        ds = load_dataset(self.yaml)
        self.assertEqual(ds.split_dirs['train'], self.root / 'train' / 'images')
        self.assertEqual(len(ds.path_warnings), 3)
        report, rows, issues, manifest, overlap = audit_dataset(ds)
        self.assertEqual(report['status'], 'pass_with_warnings')
        self.assertEqual(rows[0]['total_objects'], 3)
        self.assertEqual(rows[1]['total_objects'], 0)
        self.assertEqual(report['cross_split_source_groups'], 1)
        self.assertEqual(report['cross_split_exact_image_groups'], 1)
        self.assertEqual(len(manifest), 3)

    def test_bad_lines_not_silently_dropped(self):
        label = self.root / 'bad.txt'
        label.write_text('0 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n0 nan 0.5 0.2 0.2\n0 0.2 0.2 0 0.2\n0 0.1 0.1 0.5\n')
        boxes, issues = parse_labels(label, 2)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(len(issues), 4)
        self.assertTrue(all(i['severity'] == 'error' for i in issues))

    def test_missing_pair_blocks_audit(self):
        next((self.root / 'test' / 'labels').glob('*.txt')).unlink()
        report, *_ = audit_dataset(load_dataset(self.yaml))
        self.assertEqual(report['status'], 'fail')
        self.assertEqual(report['splits']['test']['missing_labels'], 1)

    def test_duplicate_and_out_of_bounds_flagged(self):
        label = self.root / 'bad.txt'
        label.write_text('0 0.05 0.5 0.2 0.2\n0 0.05 0.5 0.2 0.2\n')
        _, issues = parse_labels(label, 2)
        self.assertIn('box_outside_image', {i['kind'] for i in issues})
        self.assertIn('duplicate_box', {i['kind'] for i in issues})

    def test_polygon_conversion_is_explicit_and_preserves_source(self):
        label = self.root / 'polygon.txt'
        original = '1 0.1 0.2 0.4 0.2 0.4 0.6 0.1 0.6\n'
        label.write_text(original)
        strict, issues = parse_labels(label, 2)
        self.assertEqual(strict, [])
        self.assertEqual(issues[0]['severity'], 'error')
        boxes, issues = parse_labels(label, 2, convert_polygons=True)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0].x, .25)
        self.assertAlmostEqual(boxes[0].h, .4)
        self.assertEqual(issues[0]['kind'], 'polygon_converted')
        self.assertEqual(label.read_text(), original)


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.gt = [Box(0, .5, .5, .2, .2), Box(1, .2, .2, .1, .1)]

    def test_confidence_order_one_to_one_and_wrong_class(self):
        preds = [dict(box=self.gt[0], confidence=.2), dict(box=self.gt[0], confidence=.9),
                 dict(box=Box(0,.2,.2,.1,.1), confidence=.95)]
        matches, missed = match_detections(preds, self.gt, .5)
        self.assertEqual([m['status'] for m in matches], ['fp', 'tp', 'fp'])
        self.assertEqual(matches[1]['gt_index'], 0)
        self.assertEqual(matches[2]['reason'], 'class_confusion')
        self.assertEqual(missed, [1])

    def test_iou_and_empty_prediction_cases(self):
        matches, missed = match_detections([dict(box=Box(0,.8,.8,.2,.2),confidence=.8)], self.gt,.5)
        self.assertEqual(matches[0]['status'], 'fp')
        self.assertEqual(missed,[0,1])
        self.assertEqual(match_detections([],self.gt,.5),([], [0,1]))

    def test_scores_and_export_include_empty_images(self):
        p=[dict(box=self.gt[0],confidence=.2),dict(box=self.gt[0],confidence=.9)]
        self.assertEqual(symbol_scores(p,2),[.9,0.0])
        with tempfile.TemporaryDirectory() as tmp:
            records=[dict(image_id='test/images/a.jpg',predictions=p,ground_truth=self.gt),
                     dict(image_id='test/images/b.jpg',predictions=[],ground_truth=[])]
            export_records(records,['a','b'],Path(tmp),.5)
            with open(Path(tmp)/'test_symbol_scores.csv') as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertEqual(float(rows[1]['a']),0)
            with open(Path(tmp)/'test_detection_matches.csv') as f: rows=list(csv.DictReader(f))
            self.assertEqual([r['status'] for r in rows],['fp','tp','fn'])


if __name__ == '__main__':
    unittest.main()
