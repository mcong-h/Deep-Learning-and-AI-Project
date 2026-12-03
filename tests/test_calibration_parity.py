import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/perception"))
from calibration_parity import compare, choose_sample, POLICY, check_versions, extract_members, validate_evidence


def box(confidence, x=0.3):
    return (confidence, x, .5, .2, .2)


class ParityTests(unittest.TestCase):
    def test_sample_group_isolation_stability(self):
        folds = {f'g{i}': i % 4 for i in range(48)}
        rows = [dict(clean_split='val', allocation_group_id=g, clean_image_path=f'valid/images/{g}/{n}.jpg',
                     image_sha256='a'*64) for g in folds for n in range(2)]
        rows.append(dict(clean_split='test', allocation_group_id='g0'))
        selected = choose_sample(rows, folds)
        self.assertEqual(selected, choose_sample(rows[::-1], folds))
        self.assertEqual(len(selected), 32)
        self.assertEqual(len({r['allocation_group_id'] for r in selected}), 32)
        self.assertEqual([sum(r['outer_fold']==k for r in selected) for k in range(4)], [8]*4)

    def test_reordered_predictions_and_empty_pairs_pass(self):
        rows, pairs, result = compare(['one','two'], ['30C','extra'],
                                     {('one','30C'): [box(.5),box(.3,.7)]},
                                     {('one','30C'): [box(.301,.7),box(.501)]})
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(result['decision'], 'cpu_accepted')
        self.assertEqual(sum(r['presence_flip'] for r in rows), 0)

    def test_low_confidence_presence_change_matters_for_study_class(self):
        *_, result = compare(['one'], ['30C'], {('one','30C'): [box(.0011)]}, {})
        self.assertEqual(result['decision'], 'cuda_reexport_required')
        self.assertGreater(result['metrics']['study_presence_flips'], 0)

    def test_box_change_with_same_max_score_and_count(self):
        *_, result = compare(['one'], ['other'], {('one','other'): [box(.7)]},
                             {('one','other'): [box(.7,.8)]})
        self.assertEqual(result['metrics']['max_score_delta'], 0)
        self.assertEqual(result['metrics']['unmatched_above_cutoff'], 2)
        self.assertEqual(result['decision'], 'cuda_reexport_required')

    def test_reference_versions_exact(self):
        versions = {'torch':'2.14.1+cu130','Pillow':'11.3.0'}
        check_versions(versions, versions)
        with self.assertRaisesRegex(ValueError,'torch'):
            check_versions(dict(versions, torch='2.15.0'), versions)

    def test_bare_passing_decision_cannot_release_test_application(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'parity_result.json'
            path.write_text(json.dumps(dict(decision='cpu_accepted')))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                validate_evidence(path)

    def test_invalid_floating_output_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            compare(['one'], ['30C'], {}, {('one','30C'): [box(float('nan'))]})

    def test_extracts_only_verified_validation_inputs(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root/'input.tar'
            with tarfile.open(archive, 'w') as tar:
                for item in ['valid/images/one.jpg','test/images/other.jpg','data.yaml']:
                    member = tarfile.TarInfo('data/laundry_symbols_clean/'+item)
                    member.size = 3
                    tar.addfile(member, io.BytesIO(b'abc'))
            expected = {p: hashlib.sha256(b'abc').hexdigest() for p in ['valid/images/one.jpg','data.yaml']}
            extract_members(archive, root/'new', expected)
            self.assertEqual((root/'new/valid/images/one.jpg').read_bytes(), b'abc')
            self.assertFalse((root/'new/test/images/other.jpg').exists())
            expected['valid/images/one.jpg'] = '0'*64
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                extract_members(archive, root/'invalid', expected)

    def test_material_score_change_with_no_flip(self):
        *_, result = compare(['one'], ['extra'], {('one','extra'): [box(.5)]},
                             {('one','extra'): [box(.5 + POLICY['max_score_delta'] + .001)]})
        self.assertEqual(result['decision'], 'cuda_reexport_required')
