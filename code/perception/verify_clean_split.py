"""Independent integrity assertions for the saved clean split (no training)."""
import csv,hashlib,json
from pathlib import Path
from collections import defaultdict
from dataset_utils import write_json,load_dataset,ground_truth

def main():
    repo=Path(__file__).resolve().parents[2];results=repo/'results';data=repo/'data/laundry_symbols_clean'
    rows=list(csv.DictReader(open(results/'clean_split_manifest.csv')));original={r['image_id']:r for r in csv.DictReader(open(results/'dataset_audit/dataset_manifest.csv'))}
    assert len(rows)==len(original)==8043 and {r['image_id'] for r in rows}==set(original)
    for column in ['duplicate_group_id','source_family_id','allocation_group_id']:
        groups=defaultdict(set)
        for r in rows:
            if r[column]:groups[r[column]].add(r['clean_split'])
        assert all(len(v)==1 for v in groups.values()),column
    objects=0
    for r in rows:
        dest=data/r['clean_image_path'];parts=dest.relative_to(data).parts
        source=repo/'data/laundry_symbols_detection'/('valid' if r['original_split']=='val' else r['original_split'])/'labels'/Path(r['image_id']).relative_to(r['original_split']+'/images').with_suffix('.txt')
        label=data/parts[0]/'labels'/Path(*parts[2:]).with_suffix('.txt')
        assert label.read_bytes()==source.read_bytes(),'Labels changed'
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==original[r['image_id']]['image_sha256']
        objects+=len([l for l in label.read_text().splitlines() if l.strip()])
    assert objects==50305
    counts=list(csv.DictReader(open(results/'clean_class_counts.csv')))
    assert len(counts)==49
    for r in counts:
        assert int(r['train_instances'])>0,'A class is absent from training'
        assert sum(int(r[s+'_instances']) for s in ['train','val','test'])==int(r['total_instances'])
    result=dict(passed=True,images=8043,objects=objects,all_images_preserved=True,labels_byte_identical_to_prepared=True,zero_cross_split_identified_groups=True,manifest_sha256=hashlib.sha256((results/'clean_split_manifest.csv').read_bytes()).hexdigest(),source_links_sha256=hashlib.sha256((results/'source_group_links.csv').read_bytes()).hexdigest(),training_started=False)
    write_json(results/'clean_split_verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
