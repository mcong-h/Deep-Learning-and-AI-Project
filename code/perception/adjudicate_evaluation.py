"""Apply the single visually confirmed wash-label correction, then freeze labels.

Scope is the existing review only. Refuses to overwrite a prior adjudication/freeze.
Run before training or examining any model predictions.
"""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import zipfile
from dataset_utils import load_dataset, write_csv, write_json

ROOT=Path(__file__).resolve().parents[2]
RESULTS=ROOT/'results'
DATA=ROOT/'data/laundry_symbols_clean'

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    freeze_path=RESULTS/'evaluation_label_freeze.json'
    if freeze_path.exists() or (RESULTS/'evaluation_annotation_adjudication.csv').exists():
        raise FileExistsError('Adjudication already exists; never silently recreate frozen ground truth')
    manifest=list(csv.DictReader((RESULTS/'clean_split_manifest.csv').open()))
    mapping={r['image_id']:r for r in manifest}
    ds=load_dataset(DATA/'data.yaml')
    recommendations=list(csv.DictReader((RESULTS/'correction_recommendations.csv').open()))
    confirmed_rows=[r for r in recommendations if r['old_class']=='40C' and r['suggested_class']=='95C']
    if len(confirmed_rows)!=1 or mapping[confirmed_rows[0]['image_id']]['clean_split']!='val':
        raise ValueError('Expected exactly the reviewed validation correction; refusing any label mutation')
    decisions=[]
    for r in csv.DictReader((RESULTS/'wash_annotation_review.csv').open()):
        reason=r['finding']
        if r['review_status']=='likely_semantic_error':
            reason+='; drying-process modifier has no unambiguous exact replacement among the 49 classes. Retained before predictions.'
        decisions.append(dict(image_id=r['image_id'],split=r['clean_split'],gt_id=r['gt_id'],
            original_class=r['class_name'],corrected_class=r['class_name'],reason=reason,
            confidence_in_correction='not_applicable',action_taken='retained',
            prior_review_status=r['review_status'],evidence_figure=r['figure']))
    corrections=[]
    for r in recommendations:
        item=mapping[r['image_id']]
        confirmed=r['old_class']=='40C' and r['suggested_class']=='95C'
        decisions.append(dict(image_id=r['image_id'],split=item['clean_split'],gt_id=r['gt_id'],
            original_class=r['old_class'],corrected_class=r['suggested_class'] if confirmed else r['old_class'],
            reason=r['evidence'] if confirmed else 'Outside narrow wash-decision scope; retained prior recommendation: '+r['evidence'],
            confidence_in_correction='high_visual_confirmation' if confirmed else 'not_adjudicated_out_of_scope',
            action_taken='corrected_prepared_label' if confirmed else 'retained_out_of_scope',
            prior_review_status='prior_correction_recommendation',evidence_figure='figures/semantic_annotation_review.png'))
        if not confirmed: continue
        image=DATA/item['clean_image_path']; label=ds.label_path(image,item['clean_split'])
        before=label.read_bytes(); lines=before.decode().splitlines(keepends=True)
        idx=int(r['gt_id']); fields=lines[idx].split()
        assert fields[0]==str(ds.names.index(r['old_class']))
        old_line=lines[idx]; fields[0]=str(ds.names.index(r['suggested_class']))
        lines[idx]=' '.join(fields)+'\n'; after=''.join(lines).encode()
        # Atomic replacement also protects any pre-existing hardlinks.
        tmp=label.with_suffix('.adjudicated.tmp'); tmp.write_bytes(after); tmp.replace(label)
        corrections.append(dict(image_id=r['image_id'],label_path=str(label.relative_to(DATA)),gt_id=idx,
            before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=digest(label),
            old_line=old_line,new_line=lines[idx],original_dataset_modified=False))
    assert len(corrections)==1 and mapping[corrections[0]['image_id']]['clean_split']=='val'
    write_csv(RESULTS/'evaluation_annotation_adjudication.csv',decisions,list(decisions[0]))
    write_json(RESULTS/'evaluation_annotation_changes.json',corrections)
    labels=[]; counts={s:Counter() for s in ['train','val','test']}; images={s:Counter() for s in counts}
    with zipfile.ZipFile(RESULTS/'frozen_baseline_labels.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for r in manifest:
            p=ds.label_path(DATA/r['clean_image_path'],r['clean_split']); rel=str(p.relative_to(DATA))
            contents=p.read_bytes(); classes=[int(x.split()[0]) for x in contents.decode().splitlines() if x.strip()]
            counts[r['clean_split']].update(classes); images[r['clean_split']].update(set(classes))
            labels.append(dict(path=rel,sha256=hashlib.sha256(contents).hexdigest(),image_id=r['image_id'],split=r['clean_split']))
            archive.writestr(rel,contents)
    rows=[]
    for c,name in enumerate(ds.names):
        row=dict(class_id=c,class_name=name,total_instances=sum(counts[s][c] for s in counts),total_images=sum(images[s][c] for s in images))
        for s in counts: row.update({s+'_instances':counts[s][c],s+'_images':images[s][c]})
        rows.append(row)
    write_csv(RESULTS/'frozen_class_counts.csv',rows,list(rows[0]))
    prior=json.loads((RESULTS/'clean_dataset_audit/dataset_audit.json').read_text())
    prior_verification=json.loads((RESULTS/'clean_split_verification.json').read_text())
    assert prior_verification['passed'] and digest(RESULTS/'clean_split_manifest.csv')==prior_verification['manifest_sha256']
    freeze=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),schema_version=1,
        note='Pre-prediction freeze. One validation class-ID correction; zero test or training corrections. No split changes or broad re-audit.',
        labels=labels,class_names=ds.names,data_yaml_sha256=digest(DATA/'data.yaml'),
        split_manifest_sha256=digest(RESULTS/'clean_split_manifest.csv'),
        adjudication_sha256=digest(RESULTS/'evaluation_annotation_adjudication.csv'),
        label_archive_sha256=digest(RESULTS/'frozen_baseline_labels.zip'),
        image_paths=sorted(r['clean_image_path'] for r in manifest),
        completed_audit={k:prior[k] for k in ['status','errors','cross_split_source_groups','cross_split_decoded_image_groups','dataset_fingerprint']},
        completed_audit_note='Pre-adjudication image/leakage audit reused; dataset_fingerprint identifies that prior audit. Freeze SHA identifies current labels.',
        objects={s:sum(counts[s].values()) for s in counts},
        model_selection='Validation only; best checkpoint by existing Ultralytics fitness',
        evaluation=dict(conf=.001,nms_iou=.7,max_det=1000,match_iou=.5,high_conf=.8,low_conf=.3,heldout_evaluations_planned=1),
        posthoc_policy='Any future label change must be separately documented; never overwrite this baseline freeze')
    write_json(freeze_path,freeze)
    print(json.dumps({'corrections':corrections,'objects':freeze['objects'],'freeze_sha256':digest(freeze_path)},indent=2))

if __name__=='__main__': main()
