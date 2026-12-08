"""Create a separate detection dataset by converting valid polygons to enclosing boxes.

Images are hard-linked (copied if unsupported); labels are newly written. Original
files and split membership remain unchanged. Existing destinations are refused.
"""
import argparse
import os
import shutil
from pathlib import Path

from dataset_utils import SPLITS, load_dataset, parse_labels, write_csv, write_json, write_resolved_yaml, Dataset


def prepare_dataset(ds, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    # Validate all annotations and pairs before creating files.
    prepared, conversions = [], []
    for split in SPLITS:
        images = ds.images(split)
        paired = {ds.label_path(p, split) for p in images}
        labels = set((ds.split_dirs[split].parent / 'labels').rglob('*.txt'))
        if not images or labels != paired:
            raise ValueError(f'{split}: empty split or missing/orphan label pairs')
        for image in images:
            boxes, issues = parse_labels(ds.label_path(image, split), len(ds.names), convert_polygons=True)
            if any(i['severity'] == 'error' or i['kind'] in {'box_outside_image','duplicate_box'} for i in issues):
                raise ValueError(f'Cannot prepare {image.name}: {issues}')
            prepared.append((split,image,boxes))
            conversions.extend(dict(image_id=ds.image_id(image,split), **i) for i in issues if i['kind']=='polygon_converted')
    dirs = {s: destination / ('valid' if s == 'val' else s) / 'images' for s in SPLITS}
    hardlinks = copies = 0
    for split, image, boxes in prepared:
        rel = image.relative_to(ds.split_dirs[split])
        target = dirs[split] / rel
        label = dirs[split].parent / 'labels' / rel.with_suffix('.txt')
        target.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(image, target)
            hardlinks += 1
        except OSError:
            shutil.copy2(image, target)
            copies += 1
        label.write_text(''.join(f'{b.class_id} {b.x:.12g} {b.y:.12g} {b.w:.12g} {b.h:.12g}\n' for b in boxes))
    # Keep prepared YAML portable, with paths relative to its own directory.
    import yaml
    (destination / 'data.yaml').write_text(yaml.safe_dump({**{s:str(dirs[s].relative_to(destination)) for s in SPLITS},
                                                        'nc':len(ds.names),'names':ds.names},sort_keys=False))
    write_csv(destination/'polygon_conversions.csv', conversions, ['image_id','line','severity','kind','detail'])
    write_json(destination/'preparation.json', dict(images=len(prepared), converted_polygon_rows=len(conversions),
               hardlinks=hardlinks,copies=copies, rule='Normalized polygon min/max enclosing axis-aligned box',
               source_yaml_sha256=__import__('hashlib').sha256(ds.yaml_path.read_bytes()).hexdigest(),
               notes='Image hardlinks share source bytes: do not edit either image set in place. Labels are separate files.'))
    return destination/'data.yaml'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    parser.add_argument('--data-root')
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    print(prepare_dataset(load_dataset(args.data,args.data_root),args.output_dir))


if __name__=='__main__':
    main()
