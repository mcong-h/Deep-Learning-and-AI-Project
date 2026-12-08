"""Predetermined validation-only parity check against the archived CPU export."""
import argparse
import csv
import hashlib
import json
import math
import tarfile
import shutil
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from dataset_utils import Box, sha256_file, write_csv, write_json
from detection_analysis import COORDS, box_iou
from predict_detector import (BASELINE_CHECKPOINT_SHA256, BASELINE_FREEZE_SHA256,
                              initialize_inference)
from runtime_utils import fp32_arguments, load_checkpoint, reject_incomplete_nms

OFFICIAL = Path('results/official_baseline/baseline_20261203_173607.json')
MANIFEST = Path('results/clean_split_manifest.csv')
CPU_METADATA = '5b0b33a4c9f13d5ef734d1e3e5a6bd7c9d108e56ecbc6f10c5c36c58a1a4b10e'
CPU_PREDICTIONS = '9a9610f2d8ec681f9dec856f51f475dd5653c80a05196cee67b99ae1a0065345'
FOLDS = 'efaaf7416266f06879db42f2fc9ee1fa992a26f9ea8cfc18a7e162395b8311c5'
SALT = 'phase3b-parity-v1'
STUDY = ('30C', '40C', 'DN_bleach', 'DN_wash', 'hand_wash')
BOX_IOU = .90
CONF_CUTOFF = .25
POLICY = dict(max_score_delta=.02, max_class_mean_score_delta=.005, study_presence_flips=0,
              presence_flip_fraction=.01, unmatched_box_fraction=.02, unmatched_above_cutoff=0,
              max_matched_confidence_delta=.02)


def checked(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f'Unexpected SHA-256: {path}')
    return path


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def choose_sample(rows, folds):
    """Eight distinct groups per outer fold, one image per group, without outcomes or scores."""
    def rank(key):
        return hashlib.sha256(f'{SALT}|{key}'.encode()).hexdigest()

    groups = defaultdict(list)
    for row in rows:
        if row['clean_split'] == 'val':
            groups[row['allocation_group_id']].append(row)
    if groups.keys() != folds.keys() or set(folds.values()) != set(range(4)):
        raise ValueError('Frozen validation groups and proposed folds disagree')
    sample = []
    for fold in range(4):
        candidates = sorted((g for g in groups if folds[g] == fold), key=rank)
        if len(candidates) < 8:
            raise ValueError('Fewer than eight groups in a fold')
        for group in candidates[:8]:
            row = min(groups[group], key=lambda r: rank(r['clean_image_path']))
            path = Path(row['clean_image_path'])
            suffix = path.relative_to('valid/images')
            sample.append(dict(image_id='val/images/'+suffix.as_posix(), allocation_group_id=group,
                               outer_fold=fold, image_path=path.as_posix(), image_sha256=row['image_sha256']))
    return sample


def sample_inputs(cpu_root):
    official = json.loads(checked(OFFICIAL, 'f83d3f41584ae51fe20cffc79211f16c396b00a39e224a41727306e0aa144326').read_text())
    verified_manifest = checked(MANIFEST, official['artifacts_sha256']['clean_split_manifest.csv'])
    fold_path = checked(cpu_root/'diagnostics/proposed_group_folds.csv', FOLDS)
    folds = {r['allocation_group_id']: int(r['outer_fold']) for r in read_csv(fold_path)}
    sample = choose_sample(read_csv(verified_manifest), folds)
    metadata = json.loads(checked(cpu_root/'export/validation_prediction_metadata.json', CPU_METADATA).read_text())
    if metadata['checkpoint_sha256'] != BASELINE_CHECKPOINT_SHA256 or metadata['freeze_sha256'] != BASELINE_FREEZE_SHA256:
        raise ValueError('CPU source does not use official checkpoint/freeze')
    ids = {r['image_id'] for r in sample}
    path = checked(cpu_root/'export/validation_predictions.csv', CPU_PREDICTIONS)
    with path.open(newline='') as f:
        predictions = [r for r in csv.DictReader(f) if r['image_id'] in ids]
    return official, metadata, sample, predictions


def prepare(cpu_root, data_root, output):
    _, _, sample, predictions = sample_inputs(cpu_root)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'sample.csv', sample, sample[0].keys())
    write_csv(output/'cpu_predictions.csv', predictions, predictions[0].keys())
    for row in sample:
        dest = output/row['image_path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checked(data_root/row['image_path'], row['image_sha256']), dest)
        checked(dest, row['image_sha256'])


def pair_boxes(cpu, gpu):
    """Greedily match largest same-class IoU first; each box appears in at most one match."""
    a = [Box(0, *x[1:]) for x in cpu]
    b = [Box(0, *x[1:]) for x in gpu]
    overlaps = sorted((-box_iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b))
    used_a, used_b, matches = set(), set(), []
    for neg_iou, i, j in overlaps:
        if -neg_iou < BOX_IOU:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matches.append((i, j, -neg_iou))
    return matches + [(i, None, None) for i in range(len(a)) if i not in used_a] + [
        (None, j, None) for j in range(len(b)) if j not in used_b]


def compare(ids, classes, cpu, gpu):
    """Compare boxes within image/class; tabulate every pair, including joint nondetections."""
    comparisons, boxes = [], []
    score_deltas = defaultdict(list)
    max_matched = 0.
    unmatched = unmatched_above = total_boxes = 0
    for image_id in ids:
        for name in classes:
            key = (image_id, name)
            a, b = cpu.get(key, []), gpu.get(key, [])
            if any(len(x) != 5 or not all(math.isfinite(v) for v in x)
                   or not 0 < x[0] <= 1 for x in [*a,*b]):
                raise ValueError('Invalid or nonfinite box/score for '+str(key))
            sa = max((x[0] for x in a), default=0.)
            sb = max((x[0] for x in b), default=0.)
            score_deltas[name].append(abs(sa-sb))
            comparisons.append(dict(image_id=image_id, class_name=name, cpu_count=len(a), cuda_count=len(b),
                                    count_delta=len(b)-len(a), presence_flip=int(bool(a) != bool(b)),
                                    cpu_score=sa, cuda_score=sb, abs_score_delta=abs(sa-sb)))
            total_boxes += len(a) + len(b)
            for i, j, iou in pair_boxes(a, b):
                ac = a[i][0] if i is not None else None
                bc = b[j][0] if j is not None else None
                delta = coordinate_delta = None
                if i is None or j is None:
                    unmatched += 1
                    unmatched_above += (ac if j is None else bc) >= CONF_CUTOFF
                else:
                    delta = abs(ac-bc)
                    coordinate_delta = max(abs(x-y) for x,y in zip(a[i][1:],b[j][1:]))
                    max_matched = max(max_matched, delta)
                boxes.append(dict(image_id=image_id,class_name=name,cpu_index=i,cuda_index=j,iou=iou,
                                  cpu_confidence=ac,cuda_confidence=bc,abs_confidence_delta=delta,
                                  max_abs_normalized_xywh_delta=coordinate_delta))
    metrics = dict(max_score_delta=max(map(max,score_deltas.values())),
                   max_class_mean_score_delta=max(sum(ds)/len(ds) for ds in score_deltas.values()),
                   study_presence_flips=sum(r['presence_flip'] for r in comparisons if r['class_name'] in STUDY),
                   presence_flip_fraction=sum(r['presence_flip'] for r in comparisons)/len(comparisons),
                   unmatched_box_fraction=unmatched/max(total_boxes,1), unmatched_above_cutoff=unmatched_above,
                   max_matched_confidence_delta=max_matched)
    failures = [key for key, maximum in POLICY.items() if metrics[key] > maximum]
    return comparisons, boxes, dict(decision='cuda_reexport_required' if failures else 'cpu_accepted',
                                    metrics=metrics, failed_criteria=failures, maximum_allowed=POLICY,
                                    box_matching_min_iou=BOX_IOU, unmatched_confidence_cutoff=CONF_CUTOFF,
                                    cpu_boxes=sum(map(len,cpu.values())), cuda_boxes=sum(map(len,gpu.values())),
                                    unmatched_boxes=unmatched, images=len(ids), image_class_pairs=len(comparisons))


def check_versions(actual, expected):
    for name, v in expected.items():
        if actual.get(name) != v:
            raise ValueError(f'Expected {name}=={v}, found {actual.get(name)}. Use the pinned Colab environment.')


def capture_predictor_settings(args):
    values = vars(args)
    settings = ('imgsz', 'batch', 'device', 'conf', 'iou', 'max_det',
                'rect', 'augment', 'agnostic_nms', 'classes')
    missing = set(settings) - values.keys()
    if missing:
        raise ValueError(f'Unverifiable predictor settings: {sorted(missing)}')
    return {k: values[k] for k in (*settings, 'half', 'quantize') if k in values}


def check_precision(args, backend_fp16, device, observed, images):
    if not {'half', 'quantize'}.intersection(args):
        raise ValueError('Missing predictor precision configuration')
    if (('half' in args and args['half'] is not False) or
            ('quantize' in args and args['quantize'] not in (None, 32))):
        raise ValueError(f'Predictor precision differs from FP32: {args}')
    if backend_fp16 is not False or device != 'cuda:0':
        raise ValueError(f'Expected FP32 CUDA:0 backend, found fp16={backend_fp16}, device={device}')
    expected = dict(input_dtypes=['torch.float32'], input_devices=['cuda:0'],
                    parameter_dtypes=['torch.float32'], parameter_devices=['cuda:0'],
                    autocast_enabled=[False], images_verified=images)
    if observed != expected:
        raise ValueError(f'Forward-pass precision differs from FP32 CUDA:0: {observed}')


class ForwardPrecision:
    """Observe the native module after backend setup/fusion, before its forward."""
    def __init__(self):
        self.values = {k: set() for k in ('input_dtypes', 'input_devices', 'parameter_dtypes',
                                          'parameter_devices', 'autocast_enabled')}
        self.calls = 0
        self.images = 0
        self.handle = None

    def attach(self, predictor):
        self.detach()
        # Current AutoBackend delegates .model to its PyTorch backend. Legacy
        # AutoBackend exposes the native module directly under the same name.
        self.handle = predictor.model.model.register_forward_pre_hook(self.observe)

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def observe(self, module, inputs):
        import torch
        image = inputs[0]
        self.values['input_dtypes'].add(str(image.dtype))
        self.values['input_devices'].add(str(image.device))
        self.values['autocast_enabled'].add(torch.is_autocast_enabled())
        for parameter in module.parameters():
            if parameter.is_floating_point():
                self.values['parameter_dtypes'].add(str(parameter.dtype))
                self.values['parameter_devices'].add(str(parameter.device))
        self.calls += 1

    def finish_image(self, previous_calls):
        if self.calls <= previous_calls:
            raise ValueError('No native forward pass observed for validation image')
        self.images += 1

    def evidence(self):
        return dict(images_verified=self.images, **{k: sorted(v) for k, v in self.values.items()})


def run(cpu_root, sample_root, weights, output):
    import cv2
    import platform
    import torch

    official, metadata, sample, cpu_rows = sample_inputs(cpu_root)
    names = metadata['class_names']
    actual_sample = read_csv(sample_root/'sample.csv')
    if actual_sample != [{k:str(v) for k,v in r.items()} for r in sample]:
        raise ValueError('Parity sample differs from predetermined split/manifest')
    if read_csv(sample_root/'cpu_predictions.csv') != cpu_rows:
        raise ValueError('CPU reference differs from verified export')
    checked(weights, BASELINE_CHECKPOINT_SHA256)
    versions = {p:version(p) for p in official['export_versions']}
    check_versions(versions, official['export_versions'])
    if not torch.cuda.is_available():
        raise RuntimeError('This parity run requires CUDA')
    for r in sample:
        checked(sample_root/r['image_path'], r['image_sha256'])

    cpu, gpu = defaultdict(list), defaultdict(list)
    for row in cpu_rows:
        cpu[row['image_id'],row['predicted_class_name']].append(tuple(float(row[k]) for k in ['confidence',*COORDS]))
    output.mkdir(parents=True, exist_ok=False)
    model = load_checkpoint(weights, names)
    initialize_inference(42)
    probe = ForwardPrecision()
    model.add_callback('on_predict_start', probe.attach)
    request = fp32_arguments()
    with reject_incomplete_nms():
        for r in sample:
            path = sample_root/r['image_path']
            before = probe.calls
            result, = model.predict(source=[str(path)], stream=True, imgsz=640, batch=1, device='0',
                                    conf=.001, iou=.7, max_det=1000, agnostic_nms=False, augment=False,
                                    **request, save=False, verbose=False)
            probe.finish_image(before)
            if Path(result.path).resolve() != path.resolve():
                raise ValueError('Unexpected image returned by predictor')
            boxes = result.boxes
            if boxes is not None:
                for cls, conf, xywh in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xywhn.tolist(), strict=True):
                    gpu[r['image_id'], names[int(cls)]].append((conf, *xywh))
    probe.detach()
    args = capture_predictor_settings(model.predictor.args)
    device = str(model.predictor.device)
    fp16 = model.predictor.model.fp16
    observed = probe.evidence()
    check_precision(args, fp16, device, observed, len(sample))
    rows, pairs, result = compare([r['image_id'] for r in sample], names, cpu, gpu)
    write_csv(output/'image_class_differences.csv', rows, rows[0].keys())
    write_csv(output/'box_differences.csv', pairs, pairs[0].keys())
    result.update(split='val', checkpoint_sha256=BASELINE_CHECKPOINT_SHA256, cpu_metadata_sha256=CPU_METADATA,
                  cuda_versions=versions, cpu_versions=metadata['versions'], python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  torch_float32_matmul_precision=torch.get_float32_matmul_precision(), opencv=cv2.__version__,
                  predictor_args=args, precision_request=request, forward_precision=observed,
                  actual_model_device=device, actual_model_fp16=fp16, sample_sha256=sha256_file(sample_root/'sample.csv'),
                  cpu_reference_sha256=sha256_file(sample_root/'cpu_predictions.csv'), group_count=len(sample),
                  image_class_differences_sha256=sha256_file(output/'image_class_differences.csv'),
                  box_differences_sha256=sha256_file(output/'box_differences.csv'))
    write_json(output/'parity_result.json', result)
    print(result['decision'], result['metrics'])


def validate_evidence(path):
    """Verify that the parity decision is backed by this protocol's archived comparisons."""
    result = json.loads(path.read_text())
    registry = Path(__file__).resolve().parents[2]/OFFICIAL
    official = json.loads(checked(registry, 'f83d3f41584ae51fe20cffc79211f16c396b00a39e224a41727306e0aa144326').read_text())
    expected = dict(split='val', images=32, group_count=32, image_class_pairs=32*49,
                    actual_model_device='cuda:0', actual_model_fp16=False,
                    checkpoint_sha256=BASELINE_CHECKPOINT_SHA256, cpu_metadata_sha256=CPU_METADATA,
                    cuda_versions=official['export_versions'], maximum_allowed=POLICY,
                    box_matching_min_iou=BOX_IOU, unmatched_confidence_cutoff=CONF_CUTOFF,
                    sample_sha256='1e6653e612643c067740b16b21fd03a1cbda12f161a0b0a5dbe7b9b97b045295',
                    cpu_reference_sha256='853ee6222bdddfdea726e2e1d84f16de744b0d3933bd142cbbb8315b3c165e0a')
    if any(result.get(key) != v for key,v in expected.items()):
        raise ValueError('Parity evidence is incomplete or differs from the registered protocol')
    check_precision(result['predictor_args'], result['actual_model_fp16'], result['actual_model_device'],
                    result['forward_precision'], result['images'])
    for name in ['box_differences','image_class_differences']:
        checked(path.with_name(name+'.csv'), result[name+'_sha256'])
    metrics = result['metrics']
    if set(metrics) != set(POLICY) or any(not math.isfinite(v) or v < 0 for v in metrics.values()):
        raise ValueError('Invalid parity metrics')
    failures = [k for k,limit in POLICY.items() if metrics[k] > limit]
    decision = 'cuda_reexport_required' if failures else 'cpu_accepted'
    if result['decision'] != decision or result['failed_criteria'] != failures:
        raise ValueError('Reported decision disagrees with predeclared parity limits')
    return result


def release_existing(bundle_path, evidence_path, output):
    """Bind the exact previously fitted CPU parameters to accepted CUDA evidence."""
    evidence = validate_evidence(evidence_path)
    if evidence['decision'] != 'cpu_accepted':
        raise ValueError('Material parity differences require a CUDA validation fit')
    original_hash = '023d19df61a5bd24881f87a1baec1aead6217eb2b22a6afe11c83deb64b6b393'
    bundle = json.loads(checked(bundle_path, original_hash).read_text())
    if (bundle['status'] != 'cpu_conditional' or bundle['checkpoint_sha256'] != evidence['checkpoint_sha256']
            or bundle['input_sha256']['validation_metadata'] != evidence['cpu_metadata_sha256']):
        raise ValueError('Archived CPU fit provenance mismatch')
    evidence_hash = sha256_file(evidence_path)
    bundle['input_sha256']['parity_result'] = evidence_hash
    bundle['status'] = 'frozen_ready'
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'fitted_calibrators.json', bundle)
    write_json(output/'calibration_release.json', dict(
        procedure='Release existing CPU fit after accepted CUDA parity', refit=False,
        original_fitted_calibrators_sha256=original_hash, parity_result_sha256=evidence_hash,
        released_fitted_calibrators_sha256=sha256_file(output/'fitted_calibrators.json')))


def extract_members(archive, output, expected):
    """Read only frozen validation members. Never extract test/train files from a full transfer."""
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    with tarfile.open(archive, 'r|*') as tar:
        for member in tar:
            path = Path(member.name)
            if not path.is_relative_to('data/laundry_symbols_clean'):
                continue
            rel = path.relative_to('data/laundry_symbols_clean').as_posix()
            if rel not in expected:
                continue
            if rel in seen or not member.isfile():
                raise ValueError(f'Duplicate or nonregular archive member: {rel}')
            dest = output/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as inp, dest.open('xb') as out:
                shutil.copyfileobj(inp, out)
            checked(dest, expected[rel])
            seen.add(rel)
    if seen != set(expected):
        raise ValueError(f'Archive missing {len(set(expected)-seen)} frozen validation files')
    for split in ('test','train'):
        (output/split/'images').mkdir(parents=True)


def extract_validation(archive, freeze_path, output):
    freeze = json.loads(checked(freeze_path, BASELINE_FREEZE_SHA256).read_text())
    expected = {row['clean_image_path']: row['image_sha256']
                for row in read_csv(checked(MANIFEST, freeze['split_manifest_sha256'])) if row['clean_split']=='val'}
    expected.update({row['path']:row['sha256'] for row in freeze['labels'] if row['split']=='val'})
    expected['data.yaml'] = freeze['data_yaml_sha256']
    if len(expected) != 3217:
        raise ValueError('Expected frozen YAML and 1,608 validation images and labels')
    extract_members(archive, output, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    extract = sub.add_parser('extract-validation')
    extract.add_argument('--archive', type=Path, required=True)
    extract.add_argument('--freeze', type=Path, required=True)
    extract.add_argument('--output', type=Path, required=True)
    release = sub.add_parser('release-existing')
    release.add_argument('--bundle', type=Path, required=True)
    release.add_argument('--evidence', type=Path, required=True)
    release.add_argument('--output', type=Path, required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--data-root', type=Path, required=True)
    gpu = sub.add_parser('run')
    gpu.add_argument('--sample', type=Path, required=True)
    gpu.add_argument('--weights', type=Path, required=True)
    for p in [prep,gpu]:
        p.add_argument('--cpu-root', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'extract-validation':
        extract_validation(args.archive, args.freeze, args.output)
    elif args.command == 'release-existing':
        release_existing(args.bundle, args.evidence, args.output)
    elif args.command == 'prepare':
        prepare(args.cpu_root, args.data_root, args.output)
    else:
        run(args.cpu_root, args.sample, args.weights, args.output)


if __name__ == '__main__':
    main()
