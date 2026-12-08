"""Reproducible group-aware preparation; no model fitting or semantic relabeling."""
import argparse,csv,hashlib,json,os,re,random,shutil
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from dataset_utils import load_dataset,ground_truth,write_csv,write_json,parse_labels

CANDIDATES=['30C','40C','50C','60C','70C','95C','hand_wash','DN_wash','machine_wash_delicate','machine_wash_normal','machine_wash_permanent_press','DN_bleach','bleach','non_chlorine_bleach']

def family_key(name):
    # Conservative collision handling: same generic basename remains grouped.
    return re.sub(r'(?:(?:_jpg|_jpeg|_png))+$','',name.casefold())

def build(data,manifest,out,results,seed,related_pairs=None,skip_grids=False):
    ds=load_dataset(data);out=Path(out).resolve();results=Path(results);results.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    rows=list(csv.DictReader(open(manifest)));byid={r['image_id']:r for r in rows}
    assert len(rows)==len(byid)
    families=defaultdict(list);hashes=defaultdict(list);boxes={};paths={}
    for s in ('train','val','test'):
        for p in ds.images(s):
            ident=ds.image_id(p,s);paths[ident]=p;boxes[ident]=ground_truth(ds,p,s)
    assert set(paths)==set(byid)
    parent={i:i for i in byid}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[root(b)]=root(a)
    for r in rows:
        families[family_key(r['source_key'])].append(r['image_id'])
        # Check manifest against actual image bytes; do not trust stale hashes.
        h=hashlib.sha256(paths[r['image_id']].read_bytes()).hexdigest()
        if h!=r['image_sha256']:raise ValueError('Image changed since audit')
        hashes[h].append(r['image_id'])
    # Also join byte-distinct files with identical decoded pixels.
    pixels=defaultdict(list)
    for ident,p in paths.items():
        with Image.open(p) as im:
            im=im.convert('RGB');h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        pixels[h].append(ident)
    for values in list(families.values())+list(hashes.values())+list(pixels.values()):
        for ident in values[1:]:union(values[0],ident)
    if related_pairs:
        for link in csv.DictReader(open(related_pairs)):
            union(families[link["family_a"]][0],families[link["family_b"]][0])
    groups=defaultdict(list)
    for ident in sorted(byid):groups[root(ident)].append(ident)
    members=sorted(groups.values(),key=lambda v:v[0]);gids=['g_'+hashlib.sha256('\n'.join(v).encode()).hexdigest()[:12] for v in members]
    counts=np.array([[sum(b.class_id==c for i in group for b in boxes[i]) for c in range(len(ds.names))]+[len(group)] for group in members],dtype=float)
    totals=counts.sum(0);ratios=np.array([.7,.2,.1]);target=ratios[:,None]*totals
    scale=np.maximum(totals*.1,25);scale[-1]=totals[-1]*.1
    weights=np.ones(len(totals));weights[-1]=5
    support=(counts[:,:-1]>0).sum(0)>=3
    def cost(x):
        return float(np.mean(((x-target)/scale)**2*weights)+.08*np.sum((x[:,:-1]==0)&support)+1000*np.sum(x[0,:-1]==0))
    rng=np.random.default_rng(seed);best=None
    for restart in range(20):
        assignment=rng.choice(3,len(members),p=ratios);current=np.array([counts[assignment==s].sum(0) for s in range(3)])
        value=cost(current)
        for step in range(12000):
            g=int(rng.integers(len(members)));a=int(assignment[g]);b=int(rng.integers(3))
            if a==b:continue
            trial=current.copy();trial[a]-=counts[g];trial[b]+=counts[g];v=cost(trial)
            if v<value:
                assignment[g]=b;current=trial;value=v
        if best is None or value<best[0]:best=(value,assignment.copy(),current.copy())
    assignment=best[1];splitnames=['train','val','test'];allocation={i:splitnames[assignment[k]] for k,g in enumerate(members) for i in g}
    groupid={i:gids[k] for k,g in enumerate(members) for i in g}
    duplicates={i:'dup_'+h[:16] for h,v in pixels.items() if len(v)>1 for i in v}
    manifestrows=[]
    for ident in sorted(byid):
        r=byid[ident];s=allocation[ident];folder='valid' if s=='val' else s
        # Preserve original split in path to guarantee unique names across merges.
        relative=Path(r['split'])/paths[ident].relative_to(ds.split_dirs[r['split']])
        dest=out/folder/'images'/relative;label=out/folder/'labels'/relative.with_suffix('.txt')
        dest.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(paths[ident],dest)
        except OSError:shutil.copy2(paths[ident],dest)
        shutil.copy2(ds.label_path(paths[ident],r['split']),label)
        manifestrows.append(dict(image_id=ident,original_split=r['split'],clean_split=s,duplicate_group_id=duplicates.get(ident,''),source_family_id=family_key(r['source_key']),original_source_key=r['source_key'],allocation_group_id=groupid[ident],clean_image_path=dest.relative_to(out).as_posix(),image_sha256=r['image_sha256']))
    import yaml
    (out/'data.yaml').write_text(yaml.safe_dump(dict(train='train/images',val='valid/images',test='test/images',nc=len(ds.names),names=ds.names),sort_keys=False))
    write_csv(results/'clean_split_manifest.csv',manifestrows,list(manifestrows[0]))
    classrows=[]
    for c,n in enumerate(ds.names):
        row=dict(class_id=c,class_name=n,total_instances=int(totals[c]),distinct_images=sum(any(b.class_id==c for b in boxes[i]) for i in boxes),distinct_groups=sum(counts[:,c]>0).item())
        for s in splitnames:
            selected=[i for i in byid if allocation[i]==s]
            row[s+'_instances']=sum(b.class_id==c for i in selected for b in boxes[i])
            row[s+'_images']=sum(any(b.class_id==c for b in boxes[i]) for i in selected)
            row[s+'_groups']=len({groupid[i] for i in selected if any(b.class_id==c for b in boxes[i])})
            row['original_'+s+'_instances']=sum(b.class_id==c for i in byid if byid[i]['split']==s for b in boxes[i])
        row['support_tier']='main_candidate_pending_label_review' if row['test_instances']>=100 and row['test_groups']>=10 and row['val_groups']>=5 and row['train_groups']>=10 else 'exploratory'
        classrows.append(row)
    write_csv(results/'clean_class_counts.csv',classrows,list(classrows[0]));write_csv(results/'wash_subset_counts.csv',[r for r in classrows if r['class_name'] in CANDIDATES],list(classrows[0]))
    familyrows=[]
    for key,ids in sorted(families.items()):
        familyrows.append(dict(source_family_id=key,images=len(ids),original_keys=';'.join(sorted({byid[i]['source_key'] for i in ids})),original_splits=';'.join(sorted({byid[i]['split'] for i in ids})),clean_splits=';'.join(sorted({allocation[i] for i in ids}))))
    write_csv(results/'source_family_inventory.csv',familyrows,list(familyrows[0]))
    duprows=[dict(duplicate_group_id='dup_'+h[:16],image_id=i,original_split=byid[i]['split'],clean_split=allocation[i],crossed_original_splits=len({byid[x]['split'] for x in ids})>1) for h,ids in pixels.items() if len(ids)>1 for i in ids]
    write_csv(results/'duplicate_inventory.csv',duprows,['duplicate_group_id','image_id','original_split','clean_split','crossed_original_splits'])
    summary=dict(seed=seed,original_images=dict(Counter(r['split'] for r in rows)),clean_images=dict(Counter(allocation.values())),clean_objects={s:sum(len(boxes[i]) for i in allocation if allocation[i]==s) for s in splitnames},allocation_groups={s:sum(assignment==k).item() for k,s in enumerate(splitnames)},original_prefix_groups=len({r['source_key'] for r in rows}),normalized_family_groups=len(families),union_groups=len(members),cross_split_exact_duplicate_groups=sum(len({allocation[i] for i in v})>1 for v in pixels.values()),cross_split_family_groups=sum(len({allocation[i] for i in v})>1 for v in families.values()),optimization=dict(restarts=20,proposals_per_restart=12000,cost=best[0],target_ratios=ratios.tolist()),no_semantic_relabels=True)
    write_json(results/'clean_split_summary.json',summary)
    if skip_grids:return print(json.dumps(summary,indent=2))
    # Seeded visual review: 24 random families plus eight largest, four variants each.
    fig=results/'figures'/'integrity_review';fig.mkdir(parents=True,exist_ok=True);randomizer=random.Random(seed)
    keys=sorted(families);selected=sorted(set(randomizer.sample(keys,24)+sorted(keys,key=lambda k:-len(families[k]))[:8]))
    review=[]
    for page in range((len(selected)+7)//8):
        sheet=Image.new('RGB',(960,8*225),'white');draw=ImageDraw.Draw(sheet)
        for row,key in enumerate(selected[page*8:page*8+8]):
            ids=randomizer.sample(sorted(families[key]),min(4,len(families[key])))
            draw.text((5,row*225),key[:110],fill='black')
            for col,ident in enumerate(ids):
                with Image.open(paths[ident]) as im:thumb=ImageOps.contain(im.convert('RGB'),(235,195))
                sheet.paste(thumb,(col*240,row*225+26));draw.text((col*240,row*225+13),byid[ident]['split'],fill='black');review.append(dict(page=page+1,family=key,image_id=ident))
        sheet.save(fig/f'families_{page+1}.jpg')
    write_csv(results/'family_visual_sample.csv',review,['page','family','image_id'])
    samples=[]
    for name in CANDIDATES:
        c=ds.names.index(name);options=defaultdict(list)
        for ident,bs in boxes.items():
            for idx,b in enumerate(bs):
                if b.class_id==c:options[groupid[ident]].append((ident,idx,b))
        chosen=randomizer.sample(sorted(options),min(8,len(options)));sheet=Image.new('RGB',(1200,700),'white');draw=ImageDraw.Draw(sheet)
        for k,g in enumerate(chosen):
            ident,idx,b=randomizer.choice(options[g]);x=(k%4)*300;y=(k//4)*350
            with Image.open(paths[ident]) as im:
                im=im.convert('RGB');x1,y1,x2,y2=b.xyxy();w,h=im.size
                crop=im.crop((max(0,int(x1*w)-25),max(0,int(y1*h)-25),min(w,int(x2*w)+25),min(h,int(y2*h)+45)))
                crop=ImageOps.contain(crop,(285,270));sheet.paste(crop,(x,y+55))
            draw.text((x+4,y+4),f'{name} | sample {k+1} | {allocation[ident]}',fill='black');draw.text((x+4,y+20),f'{g} GT {idx}',fill='black')
            samples.append(dict(class_name=name,sample=k+1,image_id=ident,gt_id=idx,allocation_group_id=g,clean_split=allocation[ident],figure=f'figures/integrity_review/{name}.jpg'))
        sheet.save(fig/f'{name}.jpg')
    write_csv(results/'wash_annotation_visual_sample.csv',samples,list(samples[0]))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--results-dir',default='results');p.add_argument('--seed',type=int,default=42);p.add_argument('--related-pairs');p.add_argument('--skip-grids',action='store_true');a=p.parse_args();build(a.data,a.manifest,a.output_dir,a.results_dir,a.seed,a.related_pairs,a.skip_grids)
