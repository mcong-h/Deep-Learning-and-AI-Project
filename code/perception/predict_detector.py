"""Export validation or test detections, GT, per-image symbol scores, and matched errors.

Confidences are post-NMS, uncalibrated detection scores. The standard Results.boxes
API does not expose raw logits or the full per-candidate class-score vector. Those
are not invented or reconstructed here. Suppressed/thresholded candidates are
unavailable; --conf, --nms-iou, and --max-det are recorded in metadata.
"""
import argparse
import json
from pathlib import Path
from dataset_utils import Box, load_dataset, ground_truth, sha256_file, write_json
from detection_analysis import export_records
from runtime_utils import fp32_arguments, evaluation_args, load_checkpoint, probability, provenance, reject_incomplete_nms


BASELINE_CHECKPOINT_SHA256 = 'd380d73cd260b399ebe0698102a22cda8fa9170f2ece2b248009aec30ef6e3e9'
BASELINE_FREEZE_SHA256 = '3137038f526db53ca1937f2e13bca48c376ef17dfaf9d0c52c015f96d8b0394b'
BASELINE_SETTINGS = dict(conf=.001, nms_iou=.7, imgsz=640, max_det=1000, batch=1, seed=42, match_iou=.5)


def verify_validation_inputs(args, ds, images):
    for key, expected in BASELINE_SETTINGS.items():
        if getattr(args, key) != expected:
            raise ValueError(f'Official validation export requires --{key.replace("_", "-")} {expected}')
    if not args.frozen_labels or sha256_file(Path(args.frozen_labels)) != BASELINE_FREEZE_SHA256:
        raise ValueError('Validation requires the official frozen-label manifest SHA-256')
    if sha256_file(Path(args.weights)) != BASELINE_CHECKPOINT_SHA256:
        raise ValueError('Validation requires the official best.pt checkpoint SHA-256')

    freeze = json.loads(Path(args.frozen_labels).read_text())
    if sha256_file(ds.yaml_path) != freeze['data_yaml_sha256']:
        raise ValueError('Frozen dataset YAML changed')
    root = ds.yaml_path.parent
    expected_images = {root / rel for rel in freeze['image_paths'] if rel.startswith('valid/images/')}
    if set(images) != expected_images:
        raise ValueError('Validation image paths differ from the frozen validation membership')
    expected_labels = {root / row['path']: row['sha256'] for row in freeze['labels'] if row['split'] == 'val'}
    if {ds.label_path(image, 'val') for image in images} != set(expected_labels):
        raise ValueError('Validation label paths differ from the frozen validation membership')
    for path, digest in expected_labels.items():
        if sha256_file(path) != digest:
            raise ValueError(f'Frozen validation label changed: {path}')


def initialize_inference(seed):
    import torch
    from torchvision.ops import nms
    from ultralytics.utils.torch_utils import init_seeds
    nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([.5]), .7)
    init_seeds(seed, deterministic=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    evaluation_args(parser)
    parser.add_argument('--match-iou',type=probability,default=.5)
    parser.add_argument('--high-conf',type=probability,default=.8)
    parser.add_argument('--low-conf',type=probability,default=.3)
    parser.add_argument('--examples-per-category',type=int,default=3)
    parser.add_argument('--split', choices=['test', 'val'], default='test')
    parser.set_defaults(batch=None, output_dir=None)
    args=parser.parse_args(argv)
    split = args.split
    if args.batch is None:
        args.batch = 1 if split == 'val' else 16
    if args.output_dir is None:
        args.output_dir = 'results/validation_export' if split == 'val' else 'results'
    if args.match_iou == 0 or args.low_conf >= args.high_conf or args.examples_per_category < 0:
        parser.error('Require 0 < match-iou <= 1, low-conf < high-conf, and nonnegative example count')
    ds=load_dataset(args.data,args.data_root)
    out = Path(args.output_dir).resolve()
    images = ds.images(split)
    if split == 'val':
        if out.exists():
            raise FileExistsError(f'Validation export requires a new output directory: {out}')
        verify_validation_inputs(args, ds, images)
    elif args.frozen_labels:
        from frozen_labels import verify_frozen_labels
        verify_frozen_labels(Path(args.data).resolve().parent,args.frozen_labels)
    if not images:
        raise ValueError(f'{split} split is empty')
    # Validate all labels in the selected split before writing partial research exports.
    truths={ds.image_id(p,split):ground_truth(ds,p,split) for p in images}
    by_path={p.resolve():p for p in images}
    if len(by_path) != len(images):
        raise ValueError(f'Multiple {split} filenames resolve to the same image')
    if split == 'test' and ((out/'test_predictions.csv').exists() or (out/'prediction_metadata.json').exists()):
        raise FileExistsError('Prediction outputs exist; choose a new output directory')
    model=load_checkpoint(args.weights,ds.names)
    initialize_inference(args.seed)
    seen=set(); capped=[]
    def records():
        # Explicit small lists bound image RAM; each result is exported immediately.
        for start in range(0,len(images),args.batch):
            batch=images[start:start+args.batch]
            results=model.predict(source=[str(p) for p in batch],stream=True,imgsz=args.imgsz,
                                  batch=args.batch,device=args.device,conf=args.conf,iou=args.nms_iou,
                                  max_det=args.max_det,agnostic_nms=False,augment=False,**fp32_arguments(),
                                  save=False,verbose=False)
            for result in results:
                path=by_path[Path(result.path).resolve()]
                image_id=ds.image_id(path,split)
                if image_id in seen:
                    raise ValueError(f'Duplicate inference result: {image_id}')
                seen.add(image_id)
                predictions=[]
                if result.boxes is not None:
                    for cls,conf,xywh in zip(result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.xywhn.cpu().tolist()):
                        predictions.append(dict(box=Box(int(cls),*map(float,xywh)),confidence=float(conf)))
                if len(predictions) >= args.max_det:
                    capped.append(image_id)
                yield dict(image_id=image_id,image_path=path,predictions=predictions,ground_truth=truths[image_id])
            print(f'Exported {min(start+args.batch,len(images))}/{len(images)} {split} images',flush=True)
    with reject_incomplete_nms():
        summary=export_records(records(),ds.names,out,args.match_iou,args.examples_per_category,args.high_conf,args.low_conf,split=split)
    if len(seen) != len(images):
        raise ValueError('Missing inference results; export is incomplete')
    metadata=dict(**provenance(args,args.weights),split=split,images=len(images),class_names=ds.names,export_complete=True,
                  coordinates='Normalized [0,1] xywh relative to original image dimensions',
                  scores='Maximum post-NMS confidence per class per image; zero when no retained detection',
                  logits_available=False,raw_logits_exported=False,pre_nms_candidates_exported=False,
                  predicted_class_selection='Ultralytics predict default: best class per candidate before class-aware NMS',
                  calibration='None; confidence is not a calibrated probability or ground truth',
                  max_det_reached_images=capped,summary_counts={k:summary[k] for k in ['tp','fp','fn']})
    metadata_file = 'prediction_metadata.json'
    if split == 'val':
        metadata_file = 'validation_prediction_metadata.json'
        metadata['freeze_sha256'] = sha256_file(Path(args.frozen_labels))
        if metadata['checkpoint_sha256'] != BASELINE_CHECKPOINT_SHA256 or metadata['freeze_sha256'] != BASELINE_FREEZE_SHA256:
            raise ValueError('Official checkpoint or freeze changed during validation export')
    write_json(out/metadata_file,metadata)
    if capped:
        print(f'WARNING: {len(capped)} images reached max-det; review truncation before downstream use')
    print(f"Saved {summary['images']} images with TP={summary['tp']}, FP={summary['fp']}, FN={summary['fn']}")


if __name__=='__main__':
    main()
