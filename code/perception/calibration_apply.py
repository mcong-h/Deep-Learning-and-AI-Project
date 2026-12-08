"""Apply a parity-cleared frozen calibration bundle to the official held-out scores."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from calibration_fit import CPU_META, OFFICIAL_CHECKPOINT, TIERS, official_baseline
from calibration_models import predict
from dataset_utils import sha256_file, write_csv, write_json


def require_ready(bundle):
    if bundle.get('checkpoint_sha256') != OFFICIAL_CHECKPOINT or bundle.get('status') != 'frozen_ready':
        raise ValueError('A parity-cleared frozen bundle for the official checkpoint is required')
    if (bundle.get('schema_version') != 1 or bundle.get('split') != 'val' or
            not bundle.get('input_sha256', {}).get('parity_result') or set(bundle.get('classes', {})) != set(TIERS)):
        raise ValueError('Missing frozen fit provenance or classes')


def apply(bundle_path, parity_path, export, output):
    bundle = json.loads(bundle_path.read_text())
    require_ready(bundle)
    if sha256_file(parity_path) != bundle['input_sha256']['parity_result']:
        raise ValueError('Parity evidence differs from fitted bundle')
    parity = json.loads(parity_path.read_text())
    if (parity.get('checkpoint_sha256') != OFFICIAL_CHECKPOINT or parity.get('cpu_metadata_sha256') != CPU_META
            or parity.get('decision') not in ('cpu_accepted', 'cuda_reexport_required')):
        raise ValueError('Invalid parity evidence')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    registry = official_baseline()
    metadata_path, scores_path = export / 'prediction_metadata.json', export / 'test_symbol_scores.csv'
    schema = registry['schemas'][scores_path.name]
    if (sha256_file(metadata_path) != registry['artifacts_sha256'][metadata_path.name] or
            sha256_file(scores_path) != schema['sha256']):
        raise ValueError('Held-out export differs from official baseline')
    meta = json.loads(metadata_path.read_text())
    if meta['checkpoint_sha256'] != OFFICIAL_CHECKPOINT:
        raise ValueError('Held-out checkpoint mismatch')
    with scores_path.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != schema['columns']:
            raise ValueError('Unexpected held-out score schema')
        records = list(reader)
    ids = [r['image_id'] for r in records]
    if len(ids) != schema['rows'] or len(set(ids)) != len(ids):
        raise ValueError('Missing or repeated held-out image scores')
    rows = []
    for name, model in bundle['classes'].items():
        scores = np.array([float(r[name]) for r in records])
        seen = scores > 0  # The pinned export's positive confidence floor excludes zero-confidence boxes.
        probability = predict(model, scores, seen)
        if not np.all((probability >= 0) & (probability <= 1)):
            raise ValueError('Invalid fitted probabilities')
        for i, value in enumerate(probability):
            rows.append(dict(image_id=ids[i], class_name=name, score=scores[i], has_detection=int(seen[i]),
                             method=model['method'], probability=value))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'application'
        write_csv(stage / 'test_calibrated_presence.csv', rows, list(rows[0]))
        write_json(stage / 'application_metadata.json', dict(
            checkpoint_sha256=OFFICIAL_CHECKPOINT, fit_sha256=sha256_file(bundle_path),
            parity_sha256=sha256_file(parity_path), score_export_sha256=schema['sha256'], classes=list(TIERS)))
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--parity-result', type=Path, required=True)
    parser.add_argument('--test-export', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    apply(args.models, args.parity_result, args.test_export, args.output)
