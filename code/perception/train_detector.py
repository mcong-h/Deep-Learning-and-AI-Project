"""Fine-tune pretrained YOLOv8n after a fresh full dataset audit.

Use --dry-run to audit and write the exact configuration without loading a model,
requesting weights, or starting optimization. This is the first-pass workflow.
"""
import argparse
import json
import time
from pathlib import Path
from dataset_utils import load_dataset, save_audit, write_json, write_resolved_yaml
from runtime_utils import positive_int, provenance, reject_incomplete_nms


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    parser.add_argument('--data-root')
    parser.add_argument('--epochs',type=positive_int,default=30)
    parser.add_argument('--batch',type=positive_int,default=16)
    parser.add_argument('--imgsz',type=positive_int,default=640)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output-dir',default='runs/laundry_yolov8n_baseline')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--frozen-labels',help='Verify frozen labels and reuse their completed audit; no broad re-audit')
    parser.add_argument('--patience',type=int,default=10,help='Early stopping patience; 0 disables it')
    args=parser.parse_args()
    if args.workers < 0:
        parser.error('--workers must be nonnegative')
    if args.patience < 0:
        parser.error('--patience must be nonnegative')
    ds=load_dataset(args.data,args.data_root)
    out=Path(args.output_dir).resolve()
    if (out/'weights').exists() or (out/'results.csv').exists():
        raise FileExistsError('Output contains a model run; choose a new --output-dir')
    if args.frozen_labels:
        from frozen_labels import verify_frozen_labels
        frozen=verify_frozen_labels(Path(args.data).resolve().parent,args.frozen_labels)
        report=frozen['completed_audit']
        write_json(out/'frozen_label_verification.json',dict(verified=True,freeze=str(Path(args.frozen_labels).resolve()),
                   freeze_sha256=__import__('hashlib').sha256(Path(args.frozen_labels).read_bytes()).hexdigest()))
    else:
        report=save_audit(ds,out/'dataset_audit',progress=True)
    if report['status']=='fail':
        raise SystemExit(f"Dataset audit failed ({report['errors']} errors); see {out/'dataset_audit'}. Training blocked.")
    if report['cross_split_source_groups'] or report['cross_split_decoded_image_groups']:
        print('WARNING: cross-split overlap detected. Existing splits are preserved; results are provisional, not independent-source generalization evidence.')
    resolved=write_resolved_yaml(ds,out/'data.resolved.yaml')
    config=dict(data=resolved,epochs=args.epochs,batch=args.batch,imgsz=args.imgsz,device=args.device,
                seed=args.seed,deterministic=True,workers=args.workers,project=str(out.parent),name=out.name,
                exist_ok=True,pretrained=True,optimizer='AdamW',lr0=.001,weight_decay=.0005,
                patience=args.patience,save=True,plots=True,cache=False,val=True,
                fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,copy_paste=0.,degrees=0.,
                hsv_h=0.,hsv_s=0.,hsv_v=0.,translate=.05,scale=.1)
    write_json(out/'run_metadata.json',dict(**provenance(args),initial_weights='yolov8n.pt',
               dataset_fingerprint=report['dataset_fingerprint'],training_started=not args.dry_run))
    write_json(out/'requested_training_config.json',config)
    if args.dry_run:
        print(json.dumps(config,indent=2))
        print('Dry run complete. No model loaded, weights downloaded, or training started.')
        return
    from ultralytics import YOLO
    model=YOLO('yolov8n.pt')
    started=time.monotonic()
    progress={}
    def record_epoch(trainer):
        if trainer.fitness == trainer.best_fitness:
            progress['best_epoch']=trainer.epoch+1
        progress.update(completed_epochs=trainer.epoch+1,best_validation_fitness=float(trainer.best_fitness),
                        training_seconds=time.monotonic()-started,complete=False)
        write_json(out/'training_progress.json',progress)
    model.add_callback('on_model_save',record_epoch)
    with reject_incomplete_nms():
        model.train(**config)
    progress.update(training_seconds=time.monotonic()-started,complete=True)
    write_json(out/'training_progress.json',progress)


if __name__=='__main__':
    main()
