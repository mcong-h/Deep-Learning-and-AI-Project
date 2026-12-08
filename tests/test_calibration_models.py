import csv
import json
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/perception'))
from calibration_models import fit_model, predict, grouped_splits, tune_logistic, proper_scores
from calibration_fit import assess_class, select, isotonic_eligible, require_official_provenance, OFFICIAL_CHECKPOINT
from calibration_apply import apply, require_ready
from calibration_fit import CPU_META, TIERS
from dataset_utils import sha256_file


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.score = np.array([0, 0, .1, .7, .9, 1.] * 4)
        self.detected = self.score > 0
        self.y = np.array([0, 1, 0, 0, 1, 1] * 4)
        self.fold = np.repeat(np.arange(4), 6)
        self.group = np.array([f'g{i}' for i in range(len(self.y))])

    def test_group_isolation_for_inner_and_outer(self):
        for train, assess in grouped_splits(self.group, self.fold):
            self.assertTrue(set(self.group[train]).isdisjoint(self.group[assess]))
            for inner_train, inner_assess in grouped_splits(self.group[train], self.fold[train]):
                self.assertTrue(set(self.group[train][inner_train]).isdisjoint(self.group[train][inner_assess]))
                self.assertTrue(set(self.group[assess]).isdisjoint(self.group[train][inner_train]))
        self.group[7] = self.group[0]
        with self.assertRaises(ValueError):
            grouped_splits(self.group, self.fold)

    def test_prevalence_estimated_on_training_rows(self):
        self.y[:6] = 1
        for train, assess in grouped_splits(self.group, self.fold):
            model = fit_model('prevalence', self.score[train], self.detected[train], self.y[train])
            np.testing.assert_equal(predict(model, self.score[assess], self.detected[assess]), self.y[train].mean())

    def test_missing_and_boundaries(self):
        for name in ['raw', 'logistic', 'isotonic', 'prevalence']:
            model = fit_model(name, self.score, self.detected, self.y, .1)
            p = predict(model, self.score, self.detected)
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
            self.assertTrue(np.all(p[~self.detected] == p[0]))
            if name != 'raw':
                self.assertTrue(0 < p[0] < 1)
            self.assertTrue(all(np.isfinite(list(proper_scores(self.y, p).values()))))
        with self.assertRaises(ValueError):
            predict({'method': 'raw'}, np.array([.7]), np.array([False]))

    def test_deterministic_and_sparse_tuning(self):
        a = tune_logistic(self.score, self.detected, self.y, self.group, self.fold)
        self.assertEqual(a, tune_logistic(self.score, self.detected, self.y, self.group, self.fold))
        self.y[:6] = 1
        sparse = tune_logistic(self.score, self.detected, self.y, self.group, self.fold)
        self.assertEqual(sparse['C'], .1)
        self.assertEqual(sparse['strategy'], 'fixed_insufficient_group_support')
        one = fit_model('logistic', self.score, self.detected, self.y * 0, .1)
        self.assertTrue(np.all(predict(one, self.score, self.detected) > 0))

    def test_outer_predictions_do_not_use_assessment_labels(self):
        splits = grouped_splits(self.group, self.fold)
        def forecast(y):
            rows, _, _, training = assess_class('30C', self.score, self.detected, y, self.group,
                                                self.group, self.fold, splits)
            return [r['probability'] for r in rows if r['outer_fold'] == 0], training['outer_training'][0]
        flipped = self.y.copy()
        flipped[self.fold == 0] = 1 - flipped[self.fold == 0]
        self.assertEqual(forecast(self.y), forecast(flipped))

    def test_isotonic_ties_monotonicity_and_small_group_gate(self):
        splits = grouped_splits(self.group, self.fold)
        self.assertFalse(isotonic_eligible(self.score, self.detected, self.y, self.group, splits))
        score = np.array([0., .1, .2, .2, .3, .4])
        y = np.array([1, 0, 1, 1, 0, 1])
        model = fit_model('isotonic', score, score > 0, y)
        np.testing.assert_allclose(predict(model, score, score > 0), [.75, 1/12, 2/3, 2/3, 2/3, 11/12])

    def test_selection_requires_both_metrics_and_fold_stability(self):
        def candidate(brier, loss, folds):
            return dict(pooled=dict(brier=brier, log_loss=loss),
                        folds=[dict(brier=x, log_loss=x) for x in folds])
        raw = candidate(.3, .5, [.5] * 4)
        stable = candidate(.2, .4, [.4, .4, .4, .6])
        unstable = candidate(.1, .3, [.3, .3, .5, .7])
        mixed = candidate(.1, .41, [.3] * 4)
        selected, _ = select(dict(raw=raw, prevalence=stable, logistic=unstable, isotonic=mixed))
        self.assertEqual(selected, 'prevalence')

    def test_application_on_synthetic_scores_and_conditional_gate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = root / 'models.json'
            bundle_path.write_text(json.dumps(dict(status='cpu_conditional', checkpoint_sha256=OFFICIAL_CHECKPOINT)))
            parity_path = root / 'parity.json'
            with self.assertRaisesRegex(ValueError, 'parity-cleared'):
                apply(bundle_path, parity_path, root, root / 'future')
            parity_path.write_text(json.dumps(dict(decision='cpu_accepted', cpu_metadata_sha256=CPU_META,
                                                   checkpoint_sha256=OFFICIAL_CHECKPOINT)))
            bundle = dict(status='frozen_ready', schema_version=1, split='val', checkpoint_sha256=OFFICIAL_CHECKPOINT,
                          input_sha256={'parity_result': sha256_file(parity_path)},
                          classes={name: {'method': 'prevalence', 'probability': .4} for name in TIERS})
            bundle_path.write_text(json.dumps(bundle))
            metadata = root / 'prediction_metadata.json'
            metadata.write_text(json.dumps(dict(checkpoint_sha256=OFFICIAL_CHECKPOINT)))
            scores = root / 'test_symbol_scores.csv'
            columns = ['image_id', *TIERS]
            with scores.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                writer.writerow(['synthetic', 0, .3, .4, 0, .8])
            registry = dict(schemas={scores.name: dict(sha256=sha256_file(scores), columns=columns, rows=1)},
                            artifacts_sha256={metadata.name: sha256_file(metadata)})
            with patch('calibration_apply.official_baseline', return_value=registry):
                apply(bundle_path, parity_path, root, root / 'future')
            with (root / 'future/test_calibrated_presence.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(r['probability']) for r in rows], [.4] * 5)
            self.assertEqual([int(r['has_detection']) for r in rows], [0, 1, 1, 0, 1])

    def test_checkpoint_and_parity_guards(self):
        meta = {'checkpoint_sha256': 'wrong', 'split': 'val'}
        with self.assertRaises(ValueError):
            require_official_provenance(meta)
        with self.assertRaises(ValueError):
            require_ready({'checkpoint_sha256': OFFICIAL_CHECKPOINT, 'status': 'cpu_conditional'})
        with self.assertRaises(ValueError):
            require_ready({'checkpoint_sha256': 'wrong', 'status': 'frozen_ready'})


if __name__ == '__main__':
    unittest.main()
