"""Evaluate a fine-tuned checkpoint on the existing held-out test split only."""
import argparse
from collections import Counter
from pathlib import Path
from dataset_utils import load_dataset, ground_truth, write_csv, write_json, write_resolved_yaml
from runtime_utils import fp32_arguments, evaluation_args, load_checkpoint, provenance, reject_incomplete_nms


def per_class_rows(box_metrics, names, gt_counts, gt_image_counts):
    indices={int(c):i for i,c in enumerate(box_metrics.ap_class_index)}
    rows=[]
    for c,name in enumerate(names):
        if not gt_counts[c]:
            values=[None]*4
        elif c in indices:
            values=[float(v) for v in box_metrics.class_result(indices[c])]
        else:
            values=[0.]*4
        rows.append(dict(class_id=c,class_name=name,ground_truth_instances=gt_counts[c],
                         ground_truth_images=gt_image_counts[c],
                         **dict(zip(['precision','recall','ap50','ap50_95'],values))))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    evaluation_args(parser)
    args=parser.parse_args()
    ds=load_dataset(args.data,args.data_root)
    if args.frozen_labels:
        from frozen_labels import verify_frozen_labels
        verify_frozen_labels(Path(args.data).resolve().parent,args.frozen_labels)
    images=ds.images('test')
    if not images:
        raise ValueError('Test split is empty')
    counts,image_counts=Counter(),Counter()
    for image in images:
        boxes=ground_truth(ds,image)
        counts.update(b.class_id for b in boxes)
        image_counts.update({b.class_id for b in boxes})
    out=Path(args.output_dir).resolve()
    if any((out/f).exists() for f in ['detection_metrics.json','per_class_metrics.csv']):
        raise FileExistsError('Evaluation outputs already exist; choose a new output directory')
    model=load_checkpoint(args.weights,ds.names)
    data=write_resolved_yaml(ds,out/'evaluation_data.resolved.yaml')
    from ultralytics.utils.torch_utils import init_seeds
    init_seeds(args.seed,deterministic=True)
    processed={}
    model.add_callback('on_val_end',lambda validator: processed.update(images=validator.seen))
    # Load the CPU NMS operator before its timed loop (especially on first import).
    import torch
    from torchvision.ops import nms
    nms(torch.tensor([[0.,0.,1.,1.]]),torch.tensor([.5]),.7)
    with reject_incomplete_nms():
        metrics=model.val(data=data,split='test',imgsz=args.imgsz,batch=args.batch,device=args.device,
                          conf=args.conf,iou=args.nms_iou,max_det=args.max_det,workers=0,
                          project=str(out),name='test_evaluation',exist_ok=False,plots=True,
                          save_json=False,augment=False,**fp32_arguments(),seed=args.seed,deterministic=True)
    if processed.get('images') != len(images):
        raise ValueError('Validator skipped test images; do not report incomplete test metrics')
    # A mismatch would mean the validator silently dropped or de-duplicated labels.
    actual=getattr(metrics,'nt_per_class',None)
    if actual is not None and any(int(actual[c]) != counts[c] for c in range(len(ds.names))):
        raise ValueError('Validator GT counts differ from source labels. Review dataset and cache before reporting metrics.')
    rows=per_class_rows(metrics.box,ds.names,counts,image_counts)
    write_csv(out/'per_class_metrics.csv',rows,list(rows[0]))
    p,r,map50,map5095=map(float,metrics.box.mean_results())
    report=dict(task='object_detection',split='test',images=len(images),ground_truth_instances=sum(counts.values()),
                map50=map50,map50_95=map5095,precision=p,recall=r,
                per_class=rows,metadata=provenance(args,args.weights),
                notes=['Task is 49-class object detection on frozen held-out labels.',
                       'Precision/recall are Ultralytics macro values at its selected F1 operating point, not at a fixed confidence of 0.5.',
                       'AP integrates precision/recall over retained candidates; --conf is the candidate floor.',
                       'Absent-test-class AP is null, never filled with global mAP.',
                       'Model selection and any future calibration belong on validation data, not this test set.',
                       'Custom confidence-ordered error matching in predict_detector.py is separate from Ultralytics AP matching.'])
    write_json(out/'detection_metrics.json',report)
    print(f'Test mAP@50={map50:.6f}, mAP@50:95={map5095:.6f}, precision={p:.6f}, recall={r:.6f}')


if __name__=='__main__':
    main()
