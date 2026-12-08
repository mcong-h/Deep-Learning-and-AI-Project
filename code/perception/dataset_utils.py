"""Strict YOLO detection data loading, non-mutating audit, and portable split resolution."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
SPLITS = ('train', 'val', 'test')


@dataclass(frozen=True)
class Box:
    class_id: int
    x: float
    y: float
    w: float
    h: float

    def xyxy(self):
        return (self.x - self.w / 2, self.y - self.h / 2,
                self.x + self.w / 2, self.y + self.h / 2)

    def coordinates(self):
        return dict(x_center=self.x, y_center=self.y, width=self.w, height=self.h)


@dataclass
class Dataset:
    yaml_path: Path
    names: list[str]
    split_dirs: dict[str, Path]
    path_warnings: list[str]

    def images(self, split):
        return sorted(p for p in self.split_dirs[split].rglob('*')
                      if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)

    def label_path(self, image, split):
        directory = self.split_dirs[split]
        return directory.parent / 'labels' / image.relative_to(directory).with_suffix('.txt')

    def image_id(self, image, split):
        # Stable across machines, preserves subdirectories, no filename-stem collisions.
        return f'{split}/images/{image.relative_to(self.split_dirs[split]).as_posix()}'


def load_dataset(path, data_root=None):
    path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(path.read_text())
    names = raw.get('names')
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
        if set(names) != set(range(len(names))):
            raise ValueError('Class IDs must be contiguous from zero')
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
        raise ValueError('names must be a nonempty list or contiguous integer mapping')
    if len(set(names)) != len(names) or 'image_id' in names:
        raise ValueError('Class names must be unique and cannot be image_id')
    if raw.get('nc', len(names)) != len(names):
        raise ValueError('nc does not match names')
    root = Path(data_root).expanduser().resolve() if data_root else Path(raw.get('path', path.parent))
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    dirs, warnings = {}, []
    for split in SPLITS:
        entry = raw.get(split)
        if not isinstance(entry, str):
            raise ValueError(f'{split}: expected one images directory in data.yaml')
        candidate = (root / entry).resolve()
        # Roboflow exports sometimes contain ../train although YAML sits beside train.
        if not candidate.is_dir() and entry.startswith('../'):
            fallback = (root / entry[3:]).resolve()
            if fallback.is_dir():
                warnings.append(f'{split}: resolved {entry!r} beside dataset YAML/root')
                candidate = fallback
        if not candidate.is_dir() or candidate.name != 'images':
            raise ValueError(f'{split}: images directory not found: {candidate}')
        dirs[split] = candidate
    if len(set(dirs.values())) != len(SPLITS):
        raise ValueError('Train, validation, and test cannot use the same images directory')
    return Dataset(path, names, dirs, warnings)


def parse_labels(path, nclasses, convert_polygons=False):
    """Return valid boxes and issues; never silently repair source annotations."""
    boxes, issues, seen = [], [], set()
    if not path.is_file():
        return [], [dict(line=0, severity='error', kind='missing_label', detail=str(path.name))]
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeError) as exc:
        return [], [dict(line=0, severity='error', kind='unreadable_label', detail=str(exc))]
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            fields = line.split()
            converted = False
            if convert_polygons and len(fields) >= 7 and len(fields) % 2 == 1:
                points = list(map(float, fields[1:]))
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in points):
                    raise ValueError('Polygon coordinates must be finite and normalized')
                xs, ys = points[::2], points[1::2]
                fields = [fields[0], (min(xs)+max(xs))/2, (min(ys)+max(ys))/2,
                          max(xs)-min(xs), max(ys)-min(ys)]
                converted = True
            if len(fields) != 5:
                raise ValueError('Expected class_id x_center y_center width height (5 fields)')
            c = int(fields[0])
            x, y, w, h = map(float, fields[1:])
            if not 0 <= c < nclasses:
                raise ValueError(f'Class ID {c} outside [0, {nclasses - 1}]')
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError('Coordinates must be finite')
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError('Centers must be [0,1], sizes (0,1]')
            box = Box(c, x, y, w, h)
        except ValueError as exc:
            issues.append(dict(line=line_no, severity='error', kind='malformed_annotation', detail=str(exc)))
            continue
        boxes.append(box)
        if converted:
            issues.append(dict(line=line_no, severity='warning', kind='polygon_converted',
                               detail='Enclosing axis-aligned box; original polygon preserved in source dataset'))
        x1, y1, x2, y2 = box.xyxy()
        if min(x1, y1) < -1e-6 or max(x2, y2) > 1 + 1e-6:
            issues.append(dict(line=line_no, severity='warning', kind='box_outside_image', detail=line))
        if box in seen:
            issues.append(dict(line=line_no, severity='warning', kind='duplicate_box', detail=line))
        seen.add(box)
    return boxes, issues


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_key(image):
    """Filename heuristic, NOT proof of common garment identity."""
    return image.stem.split('.rf.')[0]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_dataset(ds, progress=False):
    counts = {s: Counter() for s in SPLITS}
    image_counts = {s: Counter() for s in SPLITS}
    raw_counts = {s: Counter() for s in SPLITS}
    issues, manifest, stats = [], [], {}
    exact, sources, pixels = defaultdict(list), defaultdict(list), defaultdict(list)
    for split in SPLITS:
        images = ds.images(split)
        labels_dir = ds.split_dirs[split].parent / 'labels'
        labels = set(labels_dir.rglob('*.txt'))
        paired = {ds.label_path(p, split) for p in images}
        orphans = sorted(labels - paired)
        dimensions, modes = Counter(), Counter()
        empty = missing = corrupt = objects = 0
        stems = Counter(str(p.relative_to(ds.split_dirs[split]).with_suffix('')) for p in images)
        if not images:
            issues.append(dict(split=split, image_id='', line=0, severity='error', kind='empty_split', detail='No images'))
        for p in orphans:
            issues.append(dict(split=split, image_id='', line=0, severity='error', kind='orphan_label', detail=p.relative_to(labels_dir).as_posix()))
        for index, p in enumerate(images):
            image_id, label = ds.image_id(p, split), ds.label_path(p, split)
            boxes, found = parse_labels(label, len(ds.names))
            missing += not label.exists()
            if label.exists():
                try:
                    label_text = label.read_text(encoding='utf-8')
                    empty += not label_text.strip()
                    for line in label_text.splitlines():
                        fields = line.split()
                        if fields:
                            try:
                                c = int(fields[0])
                                if 0 <= c < len(ds.names):
                                    raw_counts[split][c] += 1
                            except ValueError:
                                pass
                except (OSError, UnicodeError):
                    pass
            objects += len(boxes)
            counts[split].update(b.class_id for b in boxes)
            image_counts[split].update({b.class_id for b in boxes})
            for issue in found:
                issues.append(dict(split=split, image_id=image_id, **issue))
            if stems[str(p.relative_to(ds.split_dirs[split]).with_suffix(''))] > 1:
                issues.append(dict(split=split, image_id=image_id, line=0, severity='error', kind='ambiguous_label_pair', detail='Multiple image extensions share one label'))
            width = height = 0
            image_hash = pixel_hash = ''
            try:
                image_hash = sha256_file(p)
                with Image.open(p) as im:
                    im.load()
                    width, height = im.size
                    dimensions[f'{width}x{height}'] += 1
                    modes[im.mode] += 1
                    pixel_hash = hashlib.sha256(f'{width}x{height}:'.encode() + im.convert('RGB').tobytes()).hexdigest()
                if min(width, height) < 10:
                    raise ValueError('Image smaller than 10 pixels')
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                corrupt += 1
                issues.append(dict(split=split, image_id=image_id, line=0, severity='error', kind='unreadable_image', detail=str(exc)))
            for b in boxes:
                if b.w * width < 2 or b.h * height < 2:
                    issues.append(dict(split=split, image_id=image_id, line=0, severity='warning', kind='tiny_box', detail='At least one box dimension <2 pixels'))
            row = dict(split=split, image_id=image_id, image_sha256=image_hash,
                       label_sha256=sha256_file(label) if label.exists() else '',
                       source_key=source_key(p), width=width, height=height, objects=len(boxes))
            manifest.append(row)
            if image_hash:
                exact[image_hash].append(row)
            if pixel_hash:
                pixels[pixel_hash].append(row)
            sources[row['source_key']].append(row)
            if progress and (index + 1) % 1000 == 0:
                print(f'Audited {split}: {index + 1}/{len(images)}', flush=True)
        stats[split] = dict(images=len(images), label_files=len(labels), objects=objects,
                            raw_annotation_rows=sum(raw_counts[split].values()),
                            empty_labels=empty, missing_labels=missing, orphan_labels=len(orphans),
                            unreadable_images=corrupt, dimensions=dict(dimensions), image_modes=dict(modes))
        if progress:
            print(f'{split}: {len(images)} images, {objects} objects', flush=True)
    overlaps = []
    groups_count = {}
    for kind, groups in [('exact_image', exact), ('decoded_image', pixels), ('source', sources)]:
        cross = [(key, rows) for key, rows in groups.items() if len({r['split'] for r in rows}) > 1]
        groups_count[f'cross_split_{kind}_groups'] = len(cross)
        for key, group in cross:
            for r in group:
                overlaps.append(dict(kind=kind, group=key, split=r['split'], image_id=r['image_id']))
    rows = []
    largest_train = max(raw_counts['train'].values(), default=0)
    for c, name in enumerate(ds.names):
        row = dict(class_id=c, class_name=name)
        for split in SPLITS:
            row[f'{split}_objects'] = raw_counts[split][c]
            row[f'{split}_valid_boxes'] = counts[split][c]
            row[f'{split}_images'] = image_counts[split][c]
        row['total_objects'] = sum(raw_counts[s][c] for s in SPLITS)
        row['rare_train_lt50'] = raw_counts['train'][c] < 50
        row['severe_train_lt1pct_max'] = raw_counts['train'][c] < largest_train * .01
        rows.append(row)
    errors = sum(i['severity'] == 'error' for i in issues)
    warnings = sum(i['severity'] == 'warning' for i in issues)
    has_warnings = warnings or ds.path_warnings or any(groups_count.values()) or any(r['rare_train_lt50'] for r in rows)
    report = dict(status='fail' if errors else ('pass_with_warnings' if has_warnings else 'pass'),
                  class_count=len(ds.names), total_images=sum(s['images'] for s in stats.values()),
                  total_objects=sum(s['objects'] for s in stats.values()),
                  raw_annotation_rows=sum(sum(v.values()) for v in raw_counts.values()), splits=stats,
                  errors=errors, annotation_image_warnings=warnings,
                  issue_counts=dict(Counter(i['kind'] for i in issues)), path_warnings=ds.path_warnings,
                  source_groups=len(sources), **groups_count,
                  largest_train_to_smallest_nonzero_ratio=largest_train / min((raw_counts['train'][c] for c in range(len(ds.names)) if raw_counts['train'][c]), default=1),
                  notes=['Source grouping uses filename before .rf.; common filenames alone do not prove common source.',
                         'Raw class object counts include all rows with valid class IDs; valid_boxes and per-class images include only parseable boxes.',
                         'Bounding boxes are counted as supplied, including suspicious duplicates.',
                         'Structural pass does not establish split independence or semantic annotation correctness.'])
    fingerprint = hashlib.sha256(json.dumps([ds.names, manifest], sort_keys=True).encode()).hexdigest()
    report['dataset_fingerprint'] = fingerprint
    return report, rows, issues, manifest, overlaps


def save_audit(ds, output_dir, progress=False):
    out = Path(output_dir)
    report, rows, issues, manifest, overlaps = audit_dataset(ds, progress)
    write_json(out / 'dataset_audit.json', report)
    write_csv(out / 'class_counts.csv', rows, list(rows[0]))
    write_csv(out / 'annotation_issues.csv', issues, ['split','image_id','line','severity','kind','detail'])
    write_csv(out / 'dataset_manifest.csv', manifest, ['split','image_id','image_sha256','label_sha256','source_key','width','height','objects'])
    write_csv(out / 'split_overlap.csv', overlaps, ['kind','group','split','image_id'])
    return report


def write_resolved_yaml(ds, path):
    """Runtime-only config: generated paths are absolute; source YAML is never edited."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({**{s: str(ds.split_dirs[s]) for s in SPLITS},
                                   'nc': len(ds.names), 'names': ds.names}, sort_keys=False))
    return str(path.resolve())


def ground_truth(ds, image, split='test'):
    boxes, issues = parse_labels(ds.label_path(image, split), len(ds.names))
    if any(i['severity'] == 'error' for i in issues):
        raise ValueError(f'Invalid labels for {ds.image_id(image, split)}: {issues}')
    return boxes
