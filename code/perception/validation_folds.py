"""Propose four source-disjoint calibration assessment folds from frozen validation GT."""
import argparse
import csv
from pathlib import Path

import numpy as np


def assign(groups, counts, seed=42):
    """Balance image count and positive/negative support of the three main classes."""
    rng = np.random.default_rng(seed)
    base = np.arange(len(groups)) % 4
    target = counts.sum(axis=0) / 4
    best_cost = float('inf')
    for _ in range(2000):
        fold = rng.permutation(base)
        totals = np.stack([counts[fold == k].sum(axis=0) for k in range(4)])
        cost = np.mean(((totals - target) / np.maximum(target, 1)) ** 2)
        if cost < best_cost:
            best_cost = cost
            selected = fold
    return dict(zip(groups, selected.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', type=Path, required=True)
    args = parser.parse_args()
    with (args.diagnostics / 'validation_image_class.csv').open() as f:
        reader = csv.DictReader(f)
        features = {}
        for row in reader:
            name = row['class_name']
            if name not in ('30C', '40C', 'DN_bleach'):
                continue
            values = features.setdefault(row['allocation_group_id'], np.zeros(7, dtype=int))
            index = ('30C', '40C', 'DN_bleach').index(name)
            y = int(row['y'])
            values[0] += index == 0
            values[1 + 2 * index + y] += 1
    groups = sorted(features)
    folds = assign(groups, np.stack([features[g] for g in groups]))
    with (args.diagnostics / 'proposed_group_folds.csv').open('x') as f:
        writer = csv.writer(f)
        writer.writerow(['allocation_group_id', 'outer_fold', 'images'])
        for g in groups:
            writer.writerow([g, folds[g], int(features[g][0])])


if __name__ == '__main__':
    main()
