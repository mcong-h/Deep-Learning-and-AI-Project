"""Summarize the one frozen test evaluation; never runs inference or changes labels."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset_utils import write_csv, write_json
from frozen_labels import verify_frozen_labels

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'results'

def read(name): return list(csv.DictReader((R/name).open()))

def main():
    verify_frozen_labels(ROOT/'data/laundry_symbols_clean',R/'evaluation_label_freeze.json')
    metrics=json.loads((R/'detection_metrics.json').read_text())
    progress=json.loads((ROOT/'runs/laundry_yolov8n_clean_baseline/training_progress.json').read_text())
    assert progress['complete']
    support={r['class_name']:r for r in read('clean_class_counts.csv')}
    subset={r['class_name'] for r in read('wash_subset_counts.csv')}
    names=[r['class_name'] for r in metrics['per_class']]
    matches=read('test_detection_matches.csv')
    totals=Counter(r['status'] for r in matches)
    conf={s:np.array([float(r['confidence']) for r in matches if r['status']==s]) for s in ['tp','fp']}
    per=defaultdict(Counter)
    for r in matches:
        c=int(r['true_class_id'] if r['status']=='fn' else r['predicted_class_id'])
        per[c][r['status']]+=1
        if r['status']=='fp' and float(r['confidence'])>=.8: per[c]['high_confidence_fp']+=1
        if r['status']=='tp' and float(r['confidence'])<=.3: per[c]['low_confidence_tp']+=1
    rows=[]; downstream=[]
    for r in metrics['per_class']:
        item={**r,**{k:per[r['class_id']][k] for k in ['tp','fp','fn','high_confidence_fp','low_confidence_tp']}}
        item['test_source_groups']=support[r['class_name']].get('test_groups','')
        item['research_tier']='main_candidate' if r['class_name'] in ['30C','40C','DN_bleach'] else 'exploratory'
        rows.append(item)
        if r['class_name'] in subset: downstream.append(item)
    write_csv(R/'baseline_error_counts.csv',rows,list(rows[0]))
    write_csv(R/'downstream_class_metrics.csv',downstream,list(downstream[0]))
    bins=np.linspace(0,1,51)
    plt.rcParams.update({'font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    histogram=[]
    for status,color in [('tp','#238b45'),('fp','#cb181d')]:
        vals=conf[status]; counts,_=np.histogram(vals,bins)
        axes[0].stairs(counts,bins,label=f'{status.upper()} (n={len(vals):,})',color=color)
        if len(vals): axes[1].plot(np.sort(vals),np.arange(1,len(vals)+1)/len(vals),label=status.upper(),color=color)
        histogram += [dict(status=status,bin_left=float(bins[i]),bin_right=float(bins[i+1]),count=int(n)) for i,n in enumerate(counts)]
    axes[0].set(yscale='log',xlabel='Uncalibrated detection confidence',ylabel='Count (log scale)',title='Retained candidates, conf ≥ 0.001')
    axes[1].set(xlabel='Uncalibrated detection confidence',ylabel='Empirical cumulative fraction',title='Confidence distribution by match status')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); dest=R/'figures/baseline'; dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/'confidence_distributions.png',dpi=170); plt.close(fig)
    write_csv(R/'confidence_histogram.csv',histogram,list(histogram[0]))
    highs=sorted([r for r in matches if r['status']=='fp' and float(r['confidence'])>=.8],key=lambda r:-float(r['confidence']))
    lows=sorted([r for r in matches if r['status']=='tp' and float(r['confidence'])<=.3],key=lambda r:float(r['confidence']))
    for file,items in [('high_confidence_false_positives.csv',highs),('low_confidence_true_positives.csv',lows),('missed_symbols.csv',[r for r in matches if r['status']=='fn'])]:
        write_csv(R/file,items,list(matches[0]))
    summary=dict(matching='Confidence-ordered greedy same-class IoU >= 0.5; distinct from Ultralytics AP matching',
        totals=dict(totals),high_confidence_fp=len(highs),low_confidence_tp=len(lows),
        confidence={s:{'count':len(v),'mean':float(v.mean()) if len(v) else None,'median':float(np.median(v)) if len(v) else None} for s,v in conf.items()},
        frozen_labels_verified=True,training=progress,
        main_classes=['30C','40C','DN_bleach'],
        research_caveat='Main status is a pre-training support heuristic, conditional on annotation credibility; rare safety-critical classes remain exploratory constraints.')
    write_json(R/'baseline_analysis_summary.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
