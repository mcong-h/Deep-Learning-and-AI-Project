"""Verify frozen label bytes without repeating image or leakage audits."""
import hashlib
import json
import csv
import argparse
from pathlib import Path


def verify_frozen_labels(data_root, freeze_path):
    root = Path(data_root).resolve()
    freeze = json.loads(Path(freeze_path).read_text())
    expected = {r['path']: r['sha256'] for r in freeze['labels']}
    actual = {str(p.relative_to(root)) for p in root.glob('*/labels/**/*.txt')}
    if actual != set(expected):
        raise ValueError('Frozen label inventory changed')
    if 'image_paths' in freeze:
        image_paths = {str(p.relative_to(root)) for p in root.glob('*/images/**/*') if p.is_file()}
        if image_paths != set(freeze['image_paths']):
            raise ValueError('Frozen image inventory changed')
    for rel, digest in expected.items():
        path = root / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen label changed: {rel}')
    if 'data_yaml_sha256' in freeze:
        if hashlib.sha256((root/'data.yaml').read_bytes()).hexdigest() != freeze['data_yaml_sha256']:
            raise ValueError('Frozen dataset YAML changed')
    return freeze


def verify_frozen_images(data_root, freeze, manifest_path):
    """Check transport integrity against existing hashes; never infer or rebuild groups."""
    manifest_path = Path(manifest_path)
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != freeze['split_manifest_sha256']:
        raise ValueError('Frozen split manifest changed')
    with manifest_path.open() as stream:
        rows = list(csv.DictReader(stream))
    if sorted(r['clean_image_path'] for r in rows) != sorted(freeze['image_paths']):
        raise ValueError('Frozen image membership differs from manifest')
    for row in rows:
        image = Path(data_root) / row['clean_image_path']
        if hashlib.sha256(image.read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError(f'Frozen image changed: {image}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--freeze', default='results/evaluation_label_freeze.json')
    parser.add_argument('--manifest', help='Also verify image bytes against the existing split manifest')
    args = parser.parse_args()
    frozen = verify_frozen_labels(args.data_root, args.freeze)
    if args.manifest:
        verify_frozen_images(args.data_root, frozen, args.manifest)
    print(f"Frozen dataset verified: {len(frozen['labels'])} labels; image hashes checked: {bool(args.manifest)}")
