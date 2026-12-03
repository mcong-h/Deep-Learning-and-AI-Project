import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/perception'))
import predict_detector as exporter
from dataset_utils import sha256_file


class ValidationExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data = self.root / 'data.yaml'
        self.data.write_text('train: train/images\nval: valid/images\ntest: test/images\nnames: [symbol]\n')
        for split in ('train', 'valid', 'test'):
            (self.root / split / 'images').mkdir(parents=True)
        self.image = self.root / 'valid/images/a.jpg'
        self.image.touch()
        self.label = self.root / 'valid/labels/a.txt'
        self.label.parent.mkdir()
        self.label.write_text('0 .5 .5 .2 .2\n')
        self.weights = self.root / 'best.pt'
        self.weights.write_bytes(b'fixture only')
        self.freeze = self.root / 'freeze.json'
        self.freeze.write_text(json.dumps({
            'data_yaml_sha256': sha256_file(self.data), 'image_paths': ['valid/images/a.jpg'],
            'labels': [{'split': 'val', 'path': 'valid/labels/a.txt', 'sha256': sha256_file(self.label)}],
        }))
        self.output = self.root / 'validation'
        self.args = ['--split', 'val', '--data', str(self.data), '--weights', str(self.weights),
                     '--frozen-labels', str(self.freeze), '--output-dir', str(self.output),
                     '--examples-per-category', '0']
        self.pins = patch.multiple(exporter, BASELINE_CHECKPOINT_SHA256=sha256_file(self.weights),
                                   BASELINE_FREEZE_SHA256=sha256_file(self.freeze))

    def test_validation_export_includes_empty_detections_and_records_provenance(self):
        ledger = self.root / 'heldout_evaluation_attempt.json'
        ledger.write_bytes(b'existing')
        (self.root / 'test/images/heldout.jpg').touch()
        (self.root / 'test/labels').mkdir()
        (self.root / 'test/labels/heldout.txt').write_text('deliberately invalid test-only label')
        result = SimpleNamespace(path=str(self.image), boxes=None)
        with self.pins, patch.object(exporter, 'load_checkpoint') as load, \
                patch.object(exporter, 'initialize_inference'), \
                patch.object(exporter, 'reject_incomplete_nms'):
            load.return_value.predict.return_value = [result]
            exporter.main(self.args)
        self.assertEqual(load.return_value.predict.call_args.kwargs['source'], [str(self.image)])
        self.assertEqual(load.return_value.predict.call_args.kwargs['batch'], 1)
        self.assertEqual(ledger.read_bytes(), b'existing')
        filenames = {f.name for f in self.output.iterdir()}
        self.assertEqual(filenames, {f'validation_{part}.csv' for part in (
            'predictions', 'ground_truth', 'image_manifest', 'symbol_scores', 'detection_matches'
        )} | {'validation_error_analysis.json', 'validation_prediction_metadata.json'})
        with (self.output / 'validation_image_manifest.csv').open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual((row['image_id'], row['prediction_count'], row['fn']), ('val/images/a.jpg', '0', '1'))
        metadata = json.loads((self.output / 'validation_prediction_metadata.json').read_text())
        self.assertEqual(metadata['split'], 'val')
        self.assertTrue(metadata['export_complete'])
        self.assertEqual(metadata['freeze_sha256'], sha256_file(self.freeze))
        self.assertEqual(metadata['checkpoint_sha256'], sha256_file(self.weights))
        self.assertEqual(metadata['arguments']['conf'], .001)

    def test_rejects_existing_directory_before_model_load(self):
        self.output.mkdir()
        with self.pins, patch.object(exporter, 'load_checkpoint') as load:
            with self.assertRaises(FileExistsError):
                exporter.main(self.args)
            load.assert_not_called()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_requires_exact_official_checkpoint_freeze_and_settings(self):
        with self.pins, patch.object(exporter, 'load_checkpoint') as load:
            other = self.root / 'other'
            other.write_bytes(b'unofficial')
            for key, value in (('--weights', other), ('--frozen-labels', other),
                               ('--conf', .01), ('--nms-iou', .5), ('--match-iou', .51),
                               ('--imgsz', 320), ('--batch', 2), ('--max-det', 10), ('--seed', 43)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    exporter.main([*self.args, key, str(value)])
            required = list(self.args)
            del required[required.index('--frozen-labels'):required.index('--frozen-labels') + 2]
            with self.assertRaises(ValueError):
                exporter.main(required)
            load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_changed_validation_labels_or_membership_block_export(self):
        with self.pins, patch.object(exporter, 'load_checkpoint') as load:
            extra = self.image.with_name('extra.jpg')
            extra.touch()
            with self.assertRaisesRegex(ValueError, 'image'):
                exporter.main(self.args)
            extra.unlink()
            self.label.write_text('')
            with self.assertRaisesRegex(ValueError, 'label'):
                exporter.main(self.args)
            load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_default_test_export_keeps_legacy_paths_and_test_defaults(self):
        test_image = self.root / 'test/images/test.jpg'
        test_image.touch()
        (self.root / 'test/labels').mkdir()
        (self.root / 'test/labels/test.txt').touch()
        self.output.mkdir()
        args = ['--data', str(self.data), '--weights', str(self.weights),
                '--output-dir', str(self.output), '--examples-per-category', '0']
        with patch.object(exporter, 'load_checkpoint') as load, \
                patch.object(exporter, 'initialize_inference'), patch.object(exporter, 'reject_incomplete_nms'):
            load.return_value.predict.return_value = [SimpleNamespace(path=str(test_image), boxes=None)]
            exporter.main(args)
        self.assertEqual(load.return_value.predict.call_args.kwargs['source'], [str(test_image)])
        self.assertEqual(load.return_value.predict.call_args.kwargs['batch'], 16)
        metadata = json.loads((self.output / 'prediction_metadata.json').read_text())
        self.assertEqual(metadata['split'], 'test')
        self.assertTrue((self.output / 'error_analysis.json').is_file())
        self.assertTrue((self.output / 'test_predictions.csv').is_file())
        self.assertFalse(any(self.output.glob('validation*')))
