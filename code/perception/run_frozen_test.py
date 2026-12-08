"""One frozen held-out evaluation followed by a separate research export.

Use --stage evaluate, then --stage export; alternatively run --stage all once.
An exclusive attempt ledger prevents accidental repeated test evaluation.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from dataset_utils import write_json
from frozen_labels import verify_frozen_labels
from runtime_utils import positive_int

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'results'
RUN=ROOT/'runs/laundry_yolov8n_clean_baseline'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['evaluate','export','all'],default='all')
    parser.add_argument('--device',default='0',help='CUDA device 0 by default')
    parser.add_argument('--batch',type=positive_int,default=1,help='Inference batch only; training uses 16')
    args=parser.parse_args(argv)
    progress=json.loads((RUN/'training_progress.json').read_text())
    if not progress['complete'] or progress['completed_epochs'] != 30:
        raise ValueError('The requested 30-epoch training run is not complete')
    freeze=R/'evaluation_label_freeze.json'
    verify_frozen_labels(ROOT/'data/laundry_symbols_clean',freeze)
    weights=RUN/'weights/best.pt'
    ledger=R/'heldout_evaluation_attempt.json'
    common=['--data','data/laundry_symbols_clean/data.yaml','--frozen-labels','results/evaluation_label_freeze.json',
        '--weights',str(weights),'--output-dir','results','--device',args.device,'--batch',str(args.batch),'--imgsz','640',
        '--seed','42','--conf','.001','--nms-iou','.7','--max-det','1000']
    if args.stage in ['evaluate','all']:
        state=dict(started_at_utc=datetime.now(timezone.utc).isoformat(),status='started',
            checkpoint_sha256=sha(weights),freeze_sha256=sha(freeze),attempt=1,
            evaluation_device=args.device,evaluation_batch=args.batch,
            note='Inference batch 1 by default bounds NMS work; training batch is 16. Fixed thresholds; prediction export does not select or tune the model.')
        with ledger.open('x') as stream: json.dump(state,stream,indent=2)
    else:
        state=json.loads(ledger.read_text())
        if state['status']!='evaluation_complete' or 'failure' in state:
            raise ValueError('Export requires a successful evaluation and no prior export attempt failure')
        if state['checkpoint_sha256']!=sha(weights) or state['freeze_sha256']!=sha(freeze):
            raise ValueError('Checkpoint or freeze changed since the held-out evaluation')
        if state['evaluation_device']!=args.device or state['evaluation_batch']!=args.batch:
            raise ValueError('Use the same inference device and batch for evaluation and export')
    try:
        if args.stage in ['evaluate','all']:
            with (RUN/'heldout_evaluation.log').open('x') as log:
                subprocess.run([sys.executable,'-u','code/perception/evaluate_detector.py',*common],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            verify_frozen_labels(ROOT/'data/laundry_symbols_clean',freeze)
            state.update(status='evaluation_complete',evaluation_finished_at_utc=datetime.now(timezone.utc).isoformat())
            write_json(ledger,state)
        if args.stage=='evaluate':
            print('Held-out evaluation complete. Next: --stage export with the same --device and --batch.')
            return
        archive=R/'original_split_reference'; archive.mkdir(exist_ok=True)
        for name in ['test_ground_truth.csv','ground_truth_metadata.json']:
            source=R/name
            if source.exists():
                if (archive/name).exists(): raise FileExistsError(archive/name)
                shutil.move(str(source),str(archive/name))
        with (RUN/'prediction_export.log').open('x') as log:
            subprocess.run([sys.executable,'-u','code/perception/predict_detector.py',*common,'--match-iou','.5',
                '--high-conf','.8','--low-conf','.3','--examples-per-category','3'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        verify_frozen_labels(ROOT/'data/laundry_symbols_clean',freeze)
        if sha(freeze)!=state['freeze_sha256'] or sha(weights)!=state['checkpoint_sha256']:
            raise ValueError('Checkpoint or freeze changed during evaluation/export')
        subprocess.run([sys.executable,'code/perception/summarize_baseline.py'],cwd=ROOT,check=True)
        state.update(status='evaluation_and_export_complete',finished_at_utc=datetime.now(timezone.utc).isoformat(),frozen_labels_unchanged=True)
        write_json(ledger,state)
    except Exception as exc:
        state.update(failure=str(exc),failed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(ledger,state)
        raise

if __name__=='__main__': main()
