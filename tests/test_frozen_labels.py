import json
import hashlib
import tempfile
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/perception'))
from frozen_labels import verify_frozen_labels

class FrozenLabelTests(unittest.TestCase):
    def test_change_or_missing_label_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); p=root/'valid/labels/a.txt'; p.parent.mkdir(parents=True)
            p.write_text('1 0.5 0.5 0.2 0.2\n')
            freeze={'labels':[{'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]}
            f=root/'freeze.json'; f.write_text(json.dumps(freeze))
            verify_frozen_labels(root,f)
            p.write_text('5 0.5 0.5 0.2 0.2\n')
            with self.assertRaises(ValueError): verify_frozen_labels(root,f)
            p.unlink()
            with self.assertRaises(ValueError): verify_frozen_labels(root,f)

    def test_transport_verification_rejects_modified_image(self):
        from frozen_labels import verify_frozen_images
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); image=root/'test/images/a.jpg'; image.parent.mkdir(parents=True)
            image.write_bytes(b'original-image-bytes')
            manifest=root/'manifest.csv'
            manifest.write_text('clean_image_path,image_sha256\n'+str(image.relative_to(root))+','+hashlib.sha256(image.read_bytes()).hexdigest()+'\n')
            freeze={'image_paths':[str(image.relative_to(root))], 'split_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}
            verify_frozen_images(root,freeze,manifest)
            image.write_bytes(b'changed')
            with self.assertRaises(ValueError): verify_frozen_images(root,freeze,manifest)
