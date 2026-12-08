"""Fit and assess the frozen Phase 3B protocol using validation exports only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from calibration_models import grouped_splits, fit_model, predict, proper_scores, support, tune_logistic
from dataset_utils import sha256_file, write_csv, write_json
from validation_diagnostics import (
    FROZEN_MANIFEST_SHA256, OFFICIAL_CHECKPOINT, PAIR_FIELDS, official_classes, read_rows,
    validate_metadata, validation_groups, verify_export,
)

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / 'results/official_baseline/baseline_20261203_173607.json'
PROTOCOL = ROOT / 'docs/calibration_methods.md'
CPU_META = '5b0b33a4c9f13d5ef734d1e3e5a6bd7c9d108e56ecbc6f10c5c36c58a1a4b10e'
CPU_TABLE = '346a4ad94e4af5136e2fd8ab82eacc0ce02f9da4ee3ebd29d6476c8bff52a76e'
FOLD_HASH = 'efaaf7416266f06879db42f2fc9ee1fa992a26f9ea8cfc18a7e162395b8311c5'
TIERS = dict.fromkeys(('30C', '40C', 'DN_bleach'), 'primary') | dict.fromkeys(('DN_wash', 'hand_wash'), 'secondary')


def require_official_provenance(meta):
    if meta.get('checkpoint_sha256') != OFFICIAL_CHECKPOINT or meta.get('split') != 'val':
        raise ValueError('Official checkpoint and validation split are required')


def official_baseline():
    if sha256_file(BASELINE) != 'f83d3f41584ae51fe20cffc79211f16c396b00a39e224a41727306e0aa144326':
        raise ValueError('Official baseline registry changed')
    return json.loads(BASELINE.read_text())


def readiness(meta, meta_hash, parity_path):
    require_official_provenance(meta)
    cpu = meta['arguments']['device'] == 'cpu'
    if cpu and meta_hash != CPU_META:
        raise ValueError('Unrecognized CPU validation export')
    if parity_path is None:
        if not cpu:
            raise ValueError('CUDA calibration requires parity evidence')
        return 'cpu_conditional'
    from calibration_parity import validate_evidence
    parity = validate_evidence(parity_path)
    if parity.get('checkpoint_sha256') != OFFICIAL_CHECKPOINT or parity.get('cpu_metadata_sha256') != CPU_META:
        raise ValueError('Parity result provenance mismatch')
    if cpu and parity.get('decision') == 'cpu_accepted':
        return 'frozen_ready'
    baseline = official_baseline()
    if (not cpu and parity.get('decision') == 'cuda_reexport_required' and
            meta['versions'] == baseline['export_versions'] and str(meta['arguments']['device']) in ('0', 'cuda:0')):
        return 'frozen_ready'
    raise ValueError('Validation export conflicts with parity decision or official CUDA environment')


def load_inputs(diagnostics, parity_path):
    export = diagnostics.parent / 'export'
    names = official_classes()
    meta = validate_metadata(export, names)
    files = dict(validation_metadata=export / 'validation_prediction_metadata.json',
                 diagnostics_metadata=diagnostics / 'diagnostics_metadata.json',
                 validation_image_class=diagnostics / 'validation_image_class.csv',
                 proposed_group_folds=diagnostics / 'proposed_group_folds.csv',
                 protocol=PROTOCOL, official_baseline=BASELINE)
    if parity_path:
        files['parity_result'] = parity_path
    hashes = {k: sha256_file(p) for k, p in files.items()}
    status = readiness(meta, hashes['validation_metadata'], parity_path)
    diagnostic_meta = json.loads(files['diagnostics_metadata'].read_text())
    require_official_provenance(diagnostic_meta)
    if (diagnostic_meta['export_metadata_sha256'] != hashes['validation_metadata'] or
            diagnostic_meta['manifest_sha256'] != FROZEN_MANIFEST_SHA256 or
            hashes['proposed_group_folds'] != FOLD_HASH):
        raise ValueError('Validation diagnostics or proposed fold provenance mismatch')
    image_groups = validation_groups(ROOT / 'results/clean_split_manifest.csv')
    images = sorted(image_groups)
    image_index = {img: i for i, img in enumerate(images)}
    groups = np.array([image_groups[i] for i in images])
    group_sizes = Counter(groups)
    group_fold = {}
    for row in read_rows(files['proposed_group_folds'], ('allocation_group_id', 'outer_fold', 'images')):
        g = row['allocation_group_id']
        if g in group_fold or int(row['images']) != group_sizes[g]:
            raise ValueError('Fold membership conflicts with frozen manifest')
        group_fold[g] = int(row['outer_fold'])
    if set(group_fold) != set(groups) or set(group_fold.values()) != set(range(4)):
        raise ValueError('Expected four complete official outer folds')
    folds = np.array([group_fold[g] for g in groups])
    shape = (len(images), len(names))
    scores, truth, detected = np.full(shape, np.nan), np.zeros(shape, int), np.zeros(shape, bool)
    for row in read_rows(files['validation_image_class'], PAIR_FIELDS):
        img, c = row['image_id'], int(row['class_id'])
        i = image_index[img]
        if (not 0 <= c < len(names) or row['class_name'] != names[c] or row['allocation_group_id'] != groups[i]
                or np.isfinite(scores[i, c])):
            raise ValueError('Duplicate or inconsistent validation image/class key')
        s, y, seen = float(row['score']), int(row['y']), int(row['has_detection'])
        if (not 0 <= s <= 1 or y != int(int(row['ground_truth_count']) > 0) or
                seen != int(int(row['retained_detection_count']) > 0) or (not seen and s != 0) or
                (seen and s < meta['arguments']['conf'])):
            raise ValueError('Invalid validation observation')
        scores[i, c], truth[i, c], detected[i, c] = s, y, seen
    if not np.isfinite(scores).all():
        raise ValueError('Incomplete validation table')
    if meta['arguments']['device'] == 'cpu':
        if hashes['validation_image_class'] != CPU_TABLE:
            raise ValueError('Official CPU validation table changed')
    else:
        ids, counts, boxes, raw, _, _ = verify_export(export, image_groups, names, meta)
        if (ids != images or not np.array_equal(scores, raw) or not np.array_equal(counts > 0, truth)
                or not np.array_equal(boxes > 0, detected)):
            raise ValueError('CUDA diagnostics disagree with validation export')
    return names, images, groups, folds, scores, truth, detected, meta, status, hashes


def isotonic_eligible(score, detected, y, groups, splits):
    for train, assess in splits:
        s = support(y[train & detected], groups[train & detected])
        a = support(y[assess], groups[assess])
        if (min(s['positive_groups'], s['negative_groups']) < 15 or
                min(a['positive_groups'], a['negative_groups']) < 3 or
                len(np.unique(score[train & detected])) < 20):
            return False
    return True


def select(candidates):
    incumbent = 'raw'
    challenges = []
    for challenger in candidates:
        if challenger == 'raw':
            continue
        old, new = candidates[incumbent], candidates[challenger]
        gain = {k: old['pooled'][k] - new['pooled'][k] for k in old['pooled']}
        folds = [{k: a[k] - b[k] for k in a} for a, b in zip(old['folds'], new['folds'], strict=True)]
        wins = sum(d['brier'] > 0 and d['log_loss'] > 0 for d in folds)
        accept = gain['brier'] >= .001 and gain['log_loss'] >= .002 and wins >= 3
        challenges.append(dict(incumbent=incumbent, challenger=challenger, pooled_gain=gain, fold_gains=folds,
                               folds_improving_both=wins, accepted=accept))
        if accept:
            incumbent = challenger
    return incumbent, challenges


def assess_class(name, score, detected, y, images, groups, folds, splits):
    eligible = isotonic_eligible(score, detected, y, groups, splits)
    methods = ['raw', 'prevalence', 'logistic'] + (['isotonic'] if eligible else [])
    predictions = {m: np.full(len(y), np.nan) for m in methods}
    training = []
    for train, assess in splits:
        if len(np.unique(y[assess])) != 2:
            raise ValueError(f'{name} needs descriptive-only reporting for a single-outcome outer fold')
        hp = tune_logistic(score[train], detected[train], y[train], groups[train], folds[train])
        training.append(dict(assessment_fold=int(folds[assess][0]), tuning=hp, fitted={}))
        for method in methods:
            model = fit_model(method, score[train], detected[train], y[train], hp['C'])
            training[-1]['fitted'][method] = model
            predictions[method][assess] = predict(model, score[assess], detected[assess])
    candidates, rows = {}, []
    for method, probability in predictions.items():
        if not np.all((probability >= 0) & (probability <= 1)):
            raise ValueError('Invalid or missing OOF prediction')
        candidates[method] = dict(pooled=proper_scores(y, probability),
                                  folds=[proper_scores(y[a], probability[a]) for _, a in splits])
        for i, p in enumerate(probability):
            rows.append(dict(image_id=images[i], allocation_group_id=groups[i], outer_fold=int(folds[i]),
                             class_name=name, tier=TIERS[name], y=int(y[i]), score=score[i],
                             has_detection=int(detected[i]), method=method, probability=p))
    selected, challenges = select(candidates)
    final_tuning = tune_logistic(score, detected, y, groups, folds) if selected == 'logistic' else None
    fitted = fit_model(selected, score, detected, y, final_tuning['C'] if final_tuning else .1)
    selection = dict(tier=TIERS[name], selected_method=selected, isotonic_eligible=eligible,
                     candidates=candidates, challenges=challenges)
    return rows, selection, fitted, dict(outer_training=training, full_validation_tuning=final_tuning)


def run(diagnostics, output, parity_path=None):
    if output.exists():
        raise FileExistsError(f'Choose a new calibration fit directory: {output}')
    names, images, groups, folds, scores, truth, detected, meta, status, hashes = load_inputs(diagnostics, parity_path)
    splits = grouped_splits(groups, folds)
    support_rows, oof, selected, models, audit = [], [], {}, {}, {}
    for c, name in enumerate(names):
        y, seen, raw = truth[:, c], detected[:, c], scores[:, c]
        for fold, (train, assess) in enumerate(splits):
            for partition, mask in [('train', train), ('assessment', assess)]:
                support_rows.append(dict(class_name=name, tier=TIERS.get(name, 'exploratory'), outer_fold=fold,
                                         partition=partition, **support(y[mask], groups[mask]),
                                         missing_images=int(np.sum(~seen[mask])),
                                         missing_positive_images=int(np.sum(y[mask] * ~seen[mask]))))
        if name in TIERS:
            rows, selected[name], models[name], audit[name] = assess_class(
                name, raw, seen, y, images, groups, folds, splits)
            oof.extend(rows)
    shared = dict(experiment_id='baseline_20261203_173607', checkpoint_sha256=OFFICIAL_CHECKPOINT,
                  split='val', status=status, input_sha256=hashes)
    selection = dict(**shared, classes=selected)
    features = dict(raw='Maximum retained class score, missing = 0', detected='Retained class count > 0',
                    logistic=['intercept', 'standardized detected-score logit or 0 if missing', 'missing indicator'],
                    score_clip=1e-6, log_loss_clip=1e-6)
    bundle = dict(**shared, schema_version=1, classes=models, features=features)
    source = Path(__file__).parent
    provenance = dict(**shared, python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                      detector_versions=meta['versions'], detector_arguments=meta['arguments'], classes=audit,
                      source_sha256={f.name: sha256_file(f) for f in (
                          source/'calibration_models.py', source/'calibration_fit.py', source/'calibration_apply.py')})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'fit'
        write_csv(stage / 'calibration_fold_support.csv', support_rows, list(support_rows[0]))
        write_csv(stage / 'validation_calibrated_oof.csv', oof, list(oof[0]))
        write_json(stage / 'calibration_selection.json', selection)
        write_json(stage / 'fitted_calibrators.json', bundle)
        write_json(stage / 'calibration_fit_provenance.json', provenance)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return selection


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parity-result', type=Path)
    args = parser.parse_args()
    selection = run(args.diagnostics, args.output, args.parity_result)
    print(selection['status'], {k: v['selected_method'] for k, v in selection['classes'].items()})
