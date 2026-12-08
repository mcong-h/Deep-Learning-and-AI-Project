"""Confidence-ordered class-aware IoU matching and lossless tabular exports."""
from __future__ import annotations

import csv
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw
from dataset_utils import write_json

COORDS = ['x_center', 'y_center', 'width', 'height']


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a.xyxy()
    bx1, by1, bx2, by2 = b.xyxy()
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = a.w * a.h + b.w * b.h - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(predictions, truths, iou_threshold=.5):
    """Descending confidence; highest-IoU unmatched same-class GT; stable index ties.

    Results stay in original prediction order. Wrong class, duplicate, or poor
    localization is an FP; every unused GT is an FN. This diagnostic is separate
    from Ultralytics' AP computation and its matching algorithm.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError('Matching IoU must be in (0,1]')
    matches, used = [None] * len(predictions), set()
    order = sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'], i))
    for i in order:
        box = predictions[i]['box']
        overlaps = [box_iou(box, gt) for gt in truths]
        eligible = [j for j, gt in enumerate(truths) if j not in used and gt.class_id == box.class_id and overlaps[j] >= iou_threshold]
        if eligible:
            j = max(eligible, key=lambda j: (overlaps[j], -j))
            used.add(j)
            matches[i] = dict(status='tp', gt_index=j, iou=overlaps[j], reason='class_and_iou_match')
        else:
            best = max(range(len(truths)), key=lambda j: overlaps[j]) if truths else None
            same_overlap = any(gt.class_id == box.class_id and overlaps[j] >= iou_threshold for j, gt in enumerate(truths))
            reason = ('duplicate_detection' if same_overlap else
                      'class_confusion' if best is not None and overlaps[best] >= iou_threshold else
                      'localization_or_background')
            matches[i] = dict(status='fp', gt_index=None,
                              iou=overlaps[best] if best is not None else 0., reason=reason,
                              nearest_gt_index=best)
    return matches, [j for j in range(len(truths)) if j not in used]


def symbol_scores(predictions, nclasses):
    scores = [0.0] * nclasses
    for prediction in predictions:
        c, confidence = prediction['box'].class_id, prediction['confidence']
        if not 0 <= c < nclasses or not 0 <= confidence <= 1:
            raise ValueError('Invalid prediction class/confidence')
        scores[c] = max(scores[c], confidence)
    return scores


def export_records(records, names, output_dir, iou_threshold=.5, examples_per_category=0,
                   high_conf=.8, low_conf=.3, *, split='test'):
    """Stream one record per image, including images without detections or GT."""
    out = Path(output_dir)
    if split not in ('val', 'test'):
        raise ValueError(f'Unsupported export split: {split}')
    prefix = 'validation' if split == 'val' else 'test'
    out.mkdir(parents=True, exist_ok=(split == 'test'))
    schemas = {
        'predictions': ['image_id','prediction_id','predicted_class_id','predicted_class_name','confidence',*COORDS],
        'ground_truth': ['image_id','gt_id','true_class_id','true_class_name',*COORDS],
        'symbol_scores': ['image_id',*names],
        'detection_matches': ['image_id','prediction_id','gt_id','status','reason','predicted_class_id','true_class_id','confidence','iou'],
        'image_manifest': ['image_id','ground_truth_count','prediction_count','tp','fp','fn'],
    }
    counts, seen_images, example_counts, example_index = Counter(), set(), Counter(), []
    categories = ['correct_high_confidence','correct_low_confidence','wrong_high_confidence',
                  'wrong_low_confidence','missed_symbols','false_positives']
    with ExitStack() as stack:
        writers = {}
        for table, fields in schemas.items():
            filename = f'{prefix}_{table}.csv'
            stream = stack.enter_context((out / filename).open('w', newline='', encoding='utf-8'))
            writers[table] = csv.DictWriter(stream, fieldnames=fields)
            writers[table].writeheader()
        for record in records:
            image_id, preds, gt = record['image_id'], record['predictions'], record['ground_truth']
            if image_id in seen_images:
                raise ValueError(f'Duplicate image_id: {image_id}')
            seen_images.add(image_id)
            matched, missed = match_detections(preds, gt, iou_threshold)
            image_counts = Counter(m['status'] for m in matched)
            image_counts['fn'] = len(missed)
            counts.update(image_counts)
            for i, pred in enumerate(preds):
                box, confidence = pred['box'], pred['confidence']
                writers['predictions'].writerow(dict(image_id=image_id, prediction_id=i,
                    predicted_class_id=box.class_id, predicted_class_name=names[box.class_id],
                    confidence=confidence, **box.coordinates()))
                m = matched[i]
                j = m['gt_index']
                writers['detection_matches'].writerow(dict(image_id=image_id, prediction_id=i,
                    gt_id=j, status=m['status'], reason=m['reason'], predicted_class_id=box.class_id,
                    true_class_id=gt[j].class_id if j is not None else '', confidence=confidence, iou=m['iou']))
            for j, box in enumerate(gt):
                writers['ground_truth'].writerow(dict(image_id=image_id, gt_id=j,
                    true_class_id=box.class_id, true_class_name=names[box.class_id], **box.coordinates()))
            for j in missed:
                writers['detection_matches'].writerow(dict(image_id=image_id, gt_id=j, status='fn',
                    reason='unmatched_ground_truth', true_class_id=gt[j].class_id))
            writers['symbol_scores'].writerow(dict(image_id=image_id, **dict(zip(names, symbol_scores(preds,len(names))))))
            writers['image_manifest'].writerow(dict(image_id=image_id, ground_truth_count=len(gt),
                prediction_count=len(preds), **{k:image_counts[k] for k in ['tp','fp','fn']}))
            if examples_per_category and 'image_path' in record:
                candidates = {c: [] for c in categories}
                for i, pred in enumerate(preds):
                    correctness = 'correct' if matched[i]['status'] == 'tp' else 'wrong'
                    if pred['confidence'] >= high_conf:
                        candidates[f'{correctness}_high_confidence'].append(('prediction', i))
                    if pred['confidence'] <= low_conf:
                        candidates[f'{correctness}_low_confidence'].append(('prediction', i))
                    if matched[i]['status'] == 'fp':
                        candidates['false_positives'].append(('prediction', i))
                candidates['missed_symbols'] = [('ground_truth', j) for j in missed]
                for category in categories:
                    if candidates[category] and example_counts[category] < examples_per_category:
                        focus_type, focus_index = candidates[category][0]
                        folder = 'validation_detection_examples' if split == 'val' else 'detection_examples'
                        file = Path('figures') / folder / f'{category}_{example_counts[category]+1:02d}.jpg'
                        draw_example(record, names, matched, focus_type, focus_index, out / file, category)
                        example_counts[category] += 1
                        example_index.append(dict(category=category, image_id=image_id, focus_type=focus_type,
                                                  focus_index=focus_index, file=file.as_posix()))
    summary = dict(images=len(seen_images), **{k:counts[k] for k in ['tp','fp','fn']},
                   matching_rule='Descending confidence, highest IoU unused same-class GT, IoU >= threshold; stable input index ties.',
                   matching_iou=iou_threshold, high_confidence=high_conf, low_confidence=low_conf,
                   categories={c: example_counts[c] for c in categories},
                   examples=example_index,
                   notes=['Wrong means unmatched FP, including class confusion, duplicate, or localization/background.',
                          'FN has no detection confidence; zero scores mean no retained detection, not confirmed absence.',
                          'Qualitative examples use the first qualifying object in sorted image order, at most one per image/category.',
                          'Categories with no qualifying detections stay empty; no examples are fabricated.'])
    summary_file = 'validation_error_analysis.json' if split == 'val' else 'error_analysis.json'
    write_json(out / summary_file, summary)
    return summary


def draw_example(record, names, matches, focus_type, focus_index, destination, category):
    """Two panels: all annotated GT at left; one focal TP/FP/FN at right."""
    with Image.open(record['image_path']) as original:
        original = original.convert('RGB')
    w, h = original.size
    canvas = Image.new('RGB', (w*2, h+80), 'white')
    canvas.paste(original, (0,80)); canvas.paste(original, (w,80))
    draw = ImageDraw.Draw(canvas)
    draw.text((8,8), category, fill='black')
    draw.text((8,28), 'Ground truth (blue); highlighted object on right', fill='black')
    def box(rect, offset, color, label=''):
        x1,y1,x2,y2 = rect.xyxy()
        coords=[max(0,min(w-1,x1*w))+offset,max(0,min(h-1,y1*h))+80,
                max(0,min(w-1,x2*w))+offset,max(0,min(h-1,y2*h))+80]
        draw.rectangle(coords, outline=color, width=3)
        if label:
            draw.text((coords[0],max(80,coords[1]-12)),label,fill=color,stroke_width=1,stroke_fill='white')
    for b in record['ground_truth']:
        box(b,0,'blue',str(b.class_id))
    if focus_type == 'ground_truth':
        b = record['ground_truth'][focus_index]
        box(b,w,'orange',names[b.class_id])
        caption = f'FN: {names[b.class_id]} (no matched detection)'
    else:
        p = record['predictions'][focus_index]; b = p['box']; m = matches[focus_index]
        box(b,w,'green' if m['status']=='tp' else 'red',names[b.class_id])
        caption = f"{m['status'].upper()} {names[b.class_id]} confidence={p['confidence']:.4f} IoU={m['iou']:.3f} {m['reason']}"
    draw.text((8,50),caption,fill='black')
    destination.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(destination,quality=90)
