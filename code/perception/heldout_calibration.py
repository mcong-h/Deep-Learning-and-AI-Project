"""Evaluate the released presence calibrators on the existing official test export."""
import argparse
import hashlib
import json
import platform
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from calibration_apply import apply
from calibration_fit import BASELINE, OFFICIAL_CHECKPOINT, TIERS, official_baseline
from calibration_parity import validate_evidence
from calibration_report import (BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, PRIMARY, SECONDARY,
                                cluster_multiplicities, evaluate, interval_rows, support)
from dataset_utils import sha256_file, write_csv, write_json
from validation_diagnostics import PAIR_FIELDS, long_table, official_classes, read_rows, verify_export

MODEL_SHA256 = '96090aa5ecc9005ded38b6c8ba7b8b16308ef9f68714f953624ff54a97c6af12'
RELEASE_SHA256 = '4d1a7bfa03ed6fcbc542f0c32cf52a79edfea5f6712e1b3ccea1651c93505fec'
TEST_IMAGES = 809
FIELDS = [*PAIR_FIELDS, 'tier', 'method', 'score_type', 'selected_score']


def read_json(path):
    return json.loads(path.read_text())


def check_annotations(archive, labels, images, truth):
    """Check official exported instance counts against every frozen test label's bytes."""
    digests = {entry['path']: entry['sha256'] for entry in labels if entry['split'] == 'test'}
    paths = [str(Path(image.replace('/images/', '/labels/', 1)).with_suffix('.txt')) for image in images]
    if set(paths) != set(digests) or len(set(paths)) != len(images):
        raise ValueError('Frozen label paths differ from held-out image inventory')
    with zipfile.ZipFile(archive) as stream:
        for i, path in enumerate(paths):
            content = stream.read(path)
            if hashlib.sha256(content).hexdigest() != digests[path]:
                raise ValueError(f'Changed frozen label: {path}')
            ids = [int(line.split()[0]) for line in content.splitlines() if line.strip()]
            if not np.array_equal(np.bincount(ids, minlength=truth.shape[1]), truth[i]):
                raise ValueError(f'Exported class counts differ from frozen annotation: {path}')


def image_class_rows(images, groups, names, truth, detections, raw, models, application):
    applied = {}
    for row in application:
        key = row['image_id'], row['class_name']
        if key in applied:
            raise ValueError(f'Duplicate calibrated output: {key}')
        applied[key] = row
    for row in long_table(images, groups, names, truth, detections, raw):
        name = row['class_name']
        method = models.get(name, {'method': 'raw'})['method']
        chosen = row['score']
        if name in models:
            key = row['image_id'], name
            entry = applied.pop(key, None)
            if (entry is None or entry['method'] != method or float(entry['score']) != chosen
                    or int(entry['has_detection']) != row['has_detection']):
                raise ValueError(f'Missing or inconsistent calibrated output: {key}')
            chosen = float(entry['probability'])
            if not 0 <= chosen <= 1 or (method == 'raw' and chosen != row['score']):
                raise ValueError(f'Invalid selected score: {key}')
        yield dict(**row, tier=TIERS.get(name, 'exploratory'), method=method,
                   score_type='raw_confidence' if method == 'raw' else 'calibrated_probability',
                   selected_score=chosen)
    if applied:
        raise ValueError('Foreign calibrated output keys')


def summarize(rows):
    by_class = defaultdict(list)
    for row in rows:
        by_class[row['class_name']].append(row)
    tables = defaultdict(list)
    for name, records in by_class.items():
        y = np.array([r['y'] for r in records])
        groups = np.array([r['allocation_group_id'] for r in records])
        seen = np.array([r['has_detection'] for r in records], bool)
        raw = np.array([r['score'] for r in records])
        selected = np.array([r['selected_score'] for r in records])
        first = records[0]
        base = {k: first[k] for k in ('class_id', 'class_name', 'tier')}
        tables['class_support'].append(dict(**base, **support(y, groups), missing_images=int((~seen).sum()),
            positives_without_detection=int(y[~seen].sum()), ground_truth_instances=sum(r['ground_truth_count'] for r in records),
            retained_boxes=sum(r['retained_detection_count'] for r in records)))
        if first['tier'] == 'exploratory':
            continue
        levels, index = np.unique(groups, return_inverse=True)
        weights = cluster_multiplicities(len(levels), BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)
        for stratum, mask in [('all', np.ones(len(y), bool)), ('missing', ~seen), ('detected', seen)]:
            base_stratum = dict(**base, stratum=stratum)
            estimates = dict(raw=raw, selected=selected)
            intervals = interval_rows(base_stratum, index, weights, mask, y, estimates)
            for item in intervals:
                series = item.pop('method')
                tables['cluster_intervals'].append(dict(**item, series=series, method=first['method'] if series == 'selected' else 'raw'))
            for series, scores in estimates.items():
                keys = dict(**base_stratum, series=series, method=first['method'] if series == 'selected' else 'raw',
                            score_type=first['score_type'] if series == 'selected' else 'raw_confidence')
                metrics, bins, _ = evaluate(y[mask], scores[mask])
                metrics['mean_score'] = metrics.pop('mean_probability')
                tables['class_metrics'].append(dict(**keys, **support(y[mask], groups[mask]), **metrics))
                tables['reliability_bins'].extend(dict(**keys, **b) for b in bins)
    return tables


def validate_inputs(export, checkpoint, parity, models):
    registry = official_baseline()
    release = models.with_name('calibration_release.json')
    evidence = validate_evidence(parity)
    if (evidence['decision'] != 'cpu_accepted' or sha256_file(models) != MODEL_SHA256
            or sha256_file(release) != RELEASE_SHA256):
        raise ValueError('The accepted CUDA parity release is required')
    record = read_json(release)
    if (record['parity_result_sha256'] != sha256_file(parity) or record['refit'] is not False
            or record['released_fitted_calibrators_sha256'] != MODEL_SHA256):
        raise ValueError('Calibration release record differs from supplied artifacts')
    freeze = export / 'evaluation_label_freeze.json'
    archive = export / 'frozen_baseline_labels.zip'
    paths = {'checkpoint': checkpoint, 'parity_result': parity, 'fitted_calibrators': models,
             'release_record': release, 'baseline_registry': BASELINE}
    expected = {'checkpoint': OFFICIAL_CHECKPOINT}
    for name in ['evaluation_label_freeze.json', 'clean_split_manifest.csv', 'prediction_metadata.json',
                 'heldout_evaluation_attempt.json']:
        paths[name] = export / name
        expected[name] = registry['artifacts_sha256'][name]
    for name, schema in registry['schemas'].items():
        if name.startswith('test_'):
            paths[name] = export / name
            expected[name] = schema['sha256']
    paths[archive.name] = archive
    expected[archive.name] = read_json(freeze)['label_archive_sha256']
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    for name, digest in expected.items():
        if digest != hashes[name]:
            raise ValueError(f'Official input digest mismatch: {name}')
    meta = read_json(export / 'prediction_metadata.json')
    ledger = read_json(export / 'heldout_evaluation_attempt.json')
    names = official_classes()
    if (meta['split'] != 'test' or meta['images'] != TEST_IMAGES or meta['class_names'] != names
            or meta['checkpoint_sha256'] != OFFICIAL_CHECKPOINT or meta['export_complete'] is not True
            or meta['arguments'] != registry['export_settings'] or meta['versions'] != registry['export_versions']
            or ledger['status'] != 'evaluation_and_export_complete' or ledger['frozen_labels_unchanged'] is not True
            or ledger['freeze_sha256'] != hashes[freeze.name] or ledger['checkpoint_sha256'] != OFFICIAL_CHECKPOINT):
        raise ValueError('Test export metadata or freeze provenance mismatch')
    return paths, hashes, names, meta


def figures(out, tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.15))
    fig.subplots_adjust(left=.075, right=.985, top=.78, bottom=.24, wspace=.28)
    handles = []
    styles = [('raw', 'o', '#ba5d27', 'Raw confidence'), ('selected', 's', '#136d78', 'Frozen estimate')]
    for series, marker, color, label in styles:
        handles.append(Line2D([], [], lw=0, marker=marker, markersize=7, markerfacecolor='none',
                              markeredgecolor=color, label=label))
    for ax, name in zip(axes, PRIMARY):
        ax.plot([0, 1], [0, 1], '--', color='#8c9396', lw=1, zorder=1)
        for series, marker, color, _ in styles:
            bins = [r for r in tables['reliability_bins'] if r['class_name'] == name and
                    r['stratum'] == 'all' and r['series'] == series and r['count']]
            n = sum(r['count'] for r in bins)
            ax.scatter([r['mean_score'] for r in bins], [r['observed_presence'] for r in bins],
                       s=[18 + 190*r['count']/n for r in bins], marker=marker, facecolors='none',
                       edgecolors=color, linewidths=1.35, zorder=2)
        method = bins[0]['method']
        ax.set(xlim=(-.04, 1.04), ylim=(-.04, 1.04), aspect='equal', title=f'{name}  ·  {method}',
               xticks=[0,.25,.5,.75,1], yticks=[0,.25,.5,.75,1])
        ax.spines[['right', 'top']].set_visible(False)
    axes[0].set_ylabel('Observed symbol presence')
    fig.supxlabel('Mean score within bin', y=.13, fontsize=10)
    fig.suptitle('Reliability of primary care-symbol scores', y=.98, fontsize=16, fontweight='bold')
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .004))
    out.mkdir(exist_ok=True)
    for suffix in ['pdf','png']:
        fig.savefig(out / f'primary_reliability.{suffix}', dpi=300, bbox_inches='tight', pad_inches=.10)
    plt.close(fig)


def write_report(out, tables, n_groups):
    lines = ['# Held-out image-level calibration', '',
             f'The official test split contains {TEST_IMAGES:,} images in {n_groups:,} frozen allocation groups. '
             'Each image contributes once to each of 49 classes, giving 39,641 observations. '
             'The measured event is presence of at least one frozen annotation for the symbol on the image.', '',
             '## Primary and secondary outcomes', '',
             'Each cell shows raw confidence → frozen selection. Smaller Brier, log loss and ECE values indicate '
             'better agreement. Larger average precision (AP) indicates better ranking. Log loss uses natural logarithms.', '',
             '| Class | Tier | Selected method | Positives / images | Brier | Log loss | ECE | Presence AP |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    lookup = {(r['class_name'], r['stratum'], r['series']): r for r in tables['class_metrics']}
    for name in PRIMARY + SECONDARY:
        raw, selected = [lookup[name, 'all', s] for s in ('raw', 'selected')]
        cells = [name, selected['tier'], selected['method'], f"{selected['positives']} / {selected['images']}"]
        for metric in ('brier', 'log_loss', 'ece', 'presence_ap'):
            cells.append(' → '.join('—' if r[metric] is None else f"{r[metric]:.4f}" for r in [raw, selected]))
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '## Images without a retained class detection', '',
                  '| Class | Positive / missing images | Observed rate | Frozen mean score | Raw Brier | Frozen Brier | Raw log loss | Frozen log loss |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name in PRIMARY + SECONDARY:
        raw, selected = [lookup[name, 'missing', s] for s in ('raw', 'selected')]
        vals = [selected['prevalence'], selected['mean_score'], raw['brier'], selected['brier'], raw['log_loss'], selected['log_loss']]
        cells = [name, f"{raw['positives']} / {raw['images']}", *['—' if v is None else f'{v:.4f}' for v in vals]]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '## Interpretation and scoring', '',
                  'The frozen DN_bleach prevalence model gives all garments the same validation prevalence. '
                  'Its tied ranking yields a test AP equal to the observed test prevalence. '
                  'A change in probability accuracy can consequently accompany loss of ranking information.', '',
                  'DN_wash and hand_wash are secondary analyses. The other 44 symbols retain raw confidence and '
                  'receive descriptive support counts only, as prespecified. Every score marked raw_confidence is '
                  'an uncalibrated detector score, including a zero for a missing class detection. '
                  'A zero score can occur on a positive annotation.', '',
                  'Brier uses the unmodified score. Log loss clips at 10⁻⁶ and 1 − 10⁻⁶. ECE uses ten equally wide '
                  'bins and includes zeros. Presence AP integrates precision at each distinct score, including ties. '
                  'Each image gets equal weight within class. The reliability figure uses mean score and observed '
                  'presence for each nonempty bin. Marker area increases with bin membership.', '',
                  'cluster_intervals.csv reports paired, image-weighted percentile 95% intervals for Brier and log loss '
                  'and for frozen-minus-raw changes. Each of 5,000 replicates resamples whole source allocation '
                  f'groups with replacement (seed {BOOTSTRAP_SEED}). Group sampling reflects sensitivity to this '
                  'source mix. Annotation errors, detector-development uncertainty and population shifts are outside '
                  'these intervals. The detector checkpoint and calibrator selection used validation data. '
                  'Held-out detection summaries had been inspected before this experiment. The test outcomes '
                  'did not enter any calibration fitting or selection.', ''])
    (out / 'heldout_calibration.md').write_text('\n'.join(lines))


def run(export, checkpoint, release_dir, parity, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    models = release_dir / 'fitted_calibrators.json'
    paths, hashes, names, meta = validate_inputs(export, checkpoint, parity, models)
    freeze = read_json(paths['evaluation_label_freeze.json'])
    groups = {}
    for row in read_rows(paths['clean_split_manifest.csv'], ['clean_split', 'allocation_group_id', 'clean_image_path']):
        if row['clean_split'] == 'test':
            image = row['clean_image_path']
            if not image.startswith('test/images/') or image in groups or not row['allocation_group_id']:
                raise ValueError(f'Invalid held-out membership: {image}')
            groups[image] = row['allocation_group_id']
    if len(groups) != TEST_IMAGES or set(groups) != {p for p in freeze['image_paths'] if p.startswith('test/')}:
        raise ValueError('Held-out manifest differs from frozen image inventory')
    images, truth, detections, scores, _, _ = verify_export(export, groups, names, meta, prefix='test')
    check_annotations(paths['frozen_baseline_labels.zip'], freeze['labels'], images, truth)
    if scores.shape != (TEST_IMAGES, 49):
        raise ValueError('Incomplete held-out image-class matrix')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        out = Path(tmp) / 'report'
        # The existing application takes only scores and metadata. Labels enter solely in the subsequent join.
        application = out / 'application'
        apply(models, parity, export, application)
        fields = ['image_id', 'class_name', 'score', 'has_detection', 'method', 'probability']
        applied = read_rows(application / 'test_calibrated_presence.csv', fields)
        rows = list(image_class_rows(images, groups, names, truth, detections, scores, read_json(models)['classes'], applied))
        write_csv(out / 'test_image_class.csv', rows, FIELDS)
        tables = summarize(rows)
        for stem, table in tables.items():
            write_csv(out / f'{stem}.csv', table, list(table[0]))
        figures(out / 'figures', tables)
        write_report(out, tables, len(set(groups.values())))
        if hashes != {name: sha256_file(path) for name, path in paths.items()}:
            raise ValueError('An input changed during held-out evaluation')
        source_files = [Path(__file__), *(Path(__file__).with_name(n + '.py') for n in
            ['calibration_apply', 'calibration_models', 'calibration_report', 'validation_diagnostics'])]
        write_json(out / 'provenance.json', dict(
            experiment_id='baseline_20261203_173607', split='test', checkpoint_sha256=OFFICIAL_CHECKPOINT,
            python=platform.python_version(), numpy=np.__version__, refit=False, input_digests_rechecked=True,
            input_sha256=hashes, implementation_sha256={p.name: sha256_file(p) for p in source_files},
            images=len(images), classes=len(names), allocation_groups=len(set(groups.values())),
            image_class_rows=len(rows), annotated_image_class_pairs=int((truth > 0).sum()),
            ground_truth_instances=int(truth.sum()), retained_predictions=int(detections.sum()),
            pairs_without_detection=int((detections == 0).sum()), export_settings=meta['arguments'],
            score_definitions={'score': 'raw maximum retained post-NMS class confidence, zero if missing',
                               'selected_score': 'frozen validation selection for study classes, otherwise raw confidence',
                               'y': 'at least one frozen annotated object of this class'},
            tier_definition={'primary': list(PRIMARY), 'secondary': list(SECONDARY), 'exploratory': 'all remaining classes'},
            interpretation='Rows marked raw_confidence are uncalibrated detector scores.'))
        products = sorted(p for p in out.rglob('*') if p.is_file())
        (out / 'SHA256SUMS.txt').write_text(''.join(f'{sha256_file(p)}  {p.relative_to(out)}\n' for p in products))
        if output.exists():
            raise FileExistsError(output)
        out.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-export', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--frozen-calibration', type=Path, required=True)
    parser.add_argument('--parity-result', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.test_export, args.checkpoint, args.frozen_calibration, args.parity_result, args.output)
