"""Export test detections, GT, per-image symbol scores, and matched errors.

Confidences are post-NMS, uncalibrated detection scores. The standard Results.boxes
API does not expose raw logits or the full per-candidate class-score vector. Those
are not invented or reconstructed here. Suppressed/thresholded candidates are
unavailable; --conf, --nms-iou, and --max-det are recorded in metadata.
"""
import argparse
from pathlib import Path
from dataset_utils import Box, load_dataset, ground_truth, write_json
from detection_analysis import export_records
from runtime_utils import evaluation_args, load_checkpoint, probability, provenance, reject_incomplete_nms


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    evaluation_args(parser)
    parser.add_argument('--match-iou',type=probability,default=.5)
    parser.add_argument('--high-conf',type=probability,default=.8)
    parser.add_argument('--low-conf',type=probability,default=.3)
    parser.add_argument('--examples-per-category',type=int,default=3)
    args=parser.parse_args()
    if args.match_iou == 0 or args.low_conf >= args.high_conf or args.examples_per_category < 0:
        parser.error('Require 0 < match-iou <= 1, low-conf < high-conf, and nonnegative example count')
    ds=load_dataset(args.data,args.data_root)
    if args.frozen_labels:
        from frozen_labels import verify_frozen_labels
        verify_frozen_labels(Path(args.data).resolve().parent,args.frozen_labels)
    images=ds.images('test')
    if not images:
        raise ValueError('Test split is empty')
    # Validate all test labels before writing partial research exports.
    truths={ds.image_id(p,'test'):ground_truth(ds,p) for p in images}
    by_path={p.resolve():p for p in images}
    if len(by_path) != len(images):
        raise ValueError('Multiple test filenames resolve to the same image')
    out=Path(args.output_dir).resolve()
    if (out/'test_predictions.csv').exists() or (out/'prediction_metadata.json').exists():
        raise FileExistsError('Prediction outputs exist; choose a new output directory')
    model=load_checkpoint(args.weights,ds.names)
    import torch
    from torchvision.ops import nms
    nms(torch.tensor([[0.,0.,1.,1.]]),torch.tensor([.5]),.7)
    from ultralytics.utils.torch_utils import init_seeds
    init_seeds(args.seed,deterministic=True)
    seen=set(); capped=[]
    def records():
        # Explicit small lists bound image RAM; each result is exported immediately.
        for start in range(0,len(images),args.batch):
            batch=images[start:start+args.batch]
            results=model.predict(source=[str(p) for p in batch],stream=True,imgsz=args.imgsz,
                                  batch=args.batch,device=args.device,conf=args.conf,iou=args.nms_iou,
                                  max_det=args.max_det,agnostic_nms=False,augment=False,half=False,
                                  save=False,verbose=False)
            for result in results:
                path=by_path[Path(result.path).resolve()]
                image_id=ds.image_id(path,'test')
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
            print(f'Exported {min(start+args.batch,len(images))}/{len(images)} test images',flush=True)
    with reject_incomplete_nms():
        summary=export_records(records(),ds.names,out,args.match_iou,args.examples_per_category,args.high_conf,args.low_conf)
    if len(seen) != len(images):
        raise ValueError('Missing inference results; export is incomplete')
    metadata=dict(**provenance(args,args.weights),split='test',images=len(images),class_names=ds.names,export_complete=True,
                  coordinates='Normalized [0,1] xywh relative to original image dimensions',
                  scores='Maximum post-NMS confidence per class per image; zero when no retained detection',
                  logits_available=False,raw_logits_exported=False,pre_nms_candidates_exported=False,
                  predicted_class_selection='Ultralytics predict default: best class per candidate before class-aware NMS',
                  calibration='None; confidence is not a calibrated probability or ground truth',
                  max_det_reached_images=capped,summary_counts={k:summary[k] for k in ['tp','fp','fn']})
    write_json(out/'prediction_metadata.json',metadata)
    if capped:
        print(f'WARNING: {len(capped)} images reached max-det; review truncation before downstream use')
    print(f"Saved {summary['images']} images with TP={summary['tp']}, FP={summary['fp']}, FN={summary['fn']}")


if __name__=='__main__':
    main()
