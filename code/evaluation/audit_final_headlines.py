"""Read-only audit of the official held-out archives and presentation estimands."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

ARCHIVES = {
    'phase3c_heldout_20261206T181143Z.zip': 'a219eb6d2352ff341764e27f17e00fd88a0bee2bf41a2b36c42397f124dc73c3',
    'phase4_5_planning_20261206T181143Z.zip': '46e55ae9e0f874ecebf4cade1a7aa5f2f6279cffcc2be29f3021fd7a8fd08453',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def archives(root):
    counts = {}
    for name, pinned in ARCHIVES.items():
        verify(digest(root/name) == pinned, name)
        with zipfile.ZipFile(root/name) as z:
            hashes = json.loads(z.read('handoff_manifest.json'))['files']
            n = 0
            for member, expected in hashes.items():
                if member.startswith('repo/'):
                    continue
                verify(digest(root/member) == expected, member)
                n += 1
            counts[name] = n
    return counts


def presence_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    q = np.clip(p, 1e-6, 1-1e-6)
    bins = np.minimum((10*p).astype(int), 9)
    ece = sum(abs(float(np.sum(y[bins==b] - p[bins==b]))) for b in range(10))/len(y)
    # At ties, evaluate precision after the full group has entered the ranking.
    order = np.argsort(-p, kind='stable')
    ends = np.flatnonzero(np.r_[p[order][:-1] != p[order][1:], True])
    tp = np.cumsum(y[order])[ends]
    ap = np.dot(np.diff(np.r_[0, tp]), tp/(ends+1)) / sum(y)
    return dict(brier=float(np.square(p-y).mean()), log_loss=float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),
                ece=float(ece), presence_ap=float(ap))


def audit(root, baseline):
    original = archives(root)
    registry = json.loads((Path(__file__).resolve().parents[2]/'results/official_baseline/baseline_20261203_173607.json').read_text())
    for name, expected in registry['artifacts_sha256'].items():
        verify(digest(baseline/'results'/name)==expected,name)
    verify(digest(baseline/registry['checkpoint_relative_path'])==registry['checkpoint_sha256'],'Checkpoint')
    detector = json.loads((baseline/'results/detection_metrics.json').read_text())
    verify(all(detector[k]==v for k,v in registry['heldout_evaluation'].items()), 'Detector metrics')
    history = read(baseline/'runs/laundry_yolov8n_clean_baseline/results.csv')
    best = max(history,key=lambda r:float(r['metrics/mAP50-95(B)']))
    verify(len(history)==30 and best == registry['validation_at_best_epoch'], 'Training record')
    split = read(baseline/'results/clean_split_manifest.csv')
    for key in ('allocation_group_id','image_sha256'):
        memberships = defaultdict(set)
        for r in split:
            memberships[r[key]].add(r['clean_split'])
        verify(all(len(s)==1 for s in memberships.values()), 'Cross-split '+key)
    rows = read(root/'heldout/test_image_class.csv')
    by_class = defaultdict(list)
    for r in rows:
        by_class[r['class_name']].append(r)
    ids={r['image_id'] for r in rows}
    verify(len(ids)==809 and len(by_class)==49 and len(rows)==39641 and
           all({r['image_id'] for r in rs}==ids for rs in by_class.values()),'Image-class completeness')
    metrics=read(root/'heldout/class_metrics.csv')
    checked=0
    for r in metrics:
        cohort=by_class[r['class_name']]
        if r['stratum']!='all':
            cohort=[v for v in cohort if (v['has_detection']=='1')==(r['stratum']=='detected')]
        pkey='score' if r['series']=='raw' else 'selected_score'
        values=presence_metrics([int(v['y']) for v in cohort],[float(v[pkey]) for v in cohort])
        verify(all(math.isclose(values[k],float(r[k]),abs_tol=1e-12) for k in values),str(r))
        checked+=1
    cases=read(root/'planning/scenario_manifest.csv')
    verify({r['image_id'] for r in cases}==ids,'Planning cohort')
    groups=defaultdict(set)
    repeats=defaultdict(list)
    for r in cases:
        groups[r['allocation_group_id']].add(r['panel'])
        repeats[r['image_id']].append(r['seed'])
    verify(all(len(p)==1 for p in groups.values()) and len(groups)==39 and
           all(len(s)==len(set(s))==3 for s in repeats.values()),'Group isolation and repeated use')
    addresses={(r['basket'],r['image_id']):r for r in cases}
    verify(len(addresses)==len(cases)==2427,'Unique scenario occurrences')
    dec=read(root/'planning/main_decisions.csv')
    tally=defaultdict(Counter)
    loads=defaultdict(set)
    for r in dec:
        key=r['basket'],r['image_id']
        c=tally[r['method']]
        if r['action']=='review':
            c['deferred']+=1
            continue
        m=addresses[key]
        loads[r['method']].add((r['basket'],r['load']))
        c['unsafe']+=int(r['violation'])
        c['safe']+=1-int(r['violation'])
        c['shortfall_cents']+=2*max(0,int(m['preferred_temp'])-int(r['temperature']))
        c['shortfall_cents']+=25*(int(m['prefer_bleach']) and not int(r['bleach']))
    for r in read(root/'planning/main_comparison.csv'):
        c=tally[r['method']]
        c['loads']=len(loads[r['method']])
        verify(all(float(r[k])==c[k] for k in ('unsafe','safe','deferred','loads')) and
               round(float(r['preference_cost'])*100)==c['shortfall_cents'], r['method'])
    # Same cluster bootstrap draws for both policies. Panels contain all seeds.
    basket_rows=[r for r in read(root/'planning/basket_results.csv') if int(r['main'])]
    draw=np.random.default_rng(17171).integers(0,8,size=(5000,8))
    def violations(method):
        a=np.zeros((8,2))
        for r in basket_rows:
            if r['method']==method:
                a[int(r['panel'])]+=[int(r['unsafe']),int(r['presented'])]
        x=a[draw].sum(axis=1)
        return 100*x[:,0]/x[:,1]
    intervals={}
    for ref in ('raw','hard'):
        lo,hi=np.percentile(violations('calibrated')-violations(ref),[2.5,97.5])
        record=next(r for r in read(root/'planning/paired_intervals.csv') if
                    r['method']=='calibrated' and r['reference']==ref and r['metric']=='violation_pct')
        verify(np.allclose([lo,hi],[float(record['low95']),float(record['high95'])]),'Paired CI')
        intervals[ref]=[float(lo),float(hi)]
    unsafe_raw=tally['raw']['unsafe']; delta=unsafe_raw-tally['calibrated']['unsafe']
    return dict(verified_original_members=original,split_images=Counter(r['clean_split'] for r in split),
                checkpoint=registry['checkpoint_sha256'],detector=registry['heldout_evaluation'],best_epoch=best['epoch'],
                unique_images=len(ids),observations=len(rows),verified_metric_rows=checked,
                unique_source_groups=len(groups),panels=len(set(r['panel'] for r in cases)),
                baskets=len(set(r['basket'] for r in cases)),presentations=len(cases),main_decision_counts=tally,
                fewer_violations=delta, reduction_points=100*delta/len(cases),relative_reduction_pct=100*delta/unsafe_raw,
                shortfall_increase=(tally['calibrated']['shortfall_cents']-tally['raw']['shortfall_cents'])/100,
                bootstrap_difference_intervals_points=intervals)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('final-experiment','baseline','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    result=audit(a.final_experiment,a.baseline)
    with a.output.open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
