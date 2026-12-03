"""Image-weighted, classwise presence models. JSON parameters are sufficient to score."""
from __future__ import annotations

import numpy as np

EPS = 1e-6
C_GRID = (.01, .1, 1., 10.)


def proper_scores(y, probability):
    clipped = np.clip(probability, EPS, 1 - EPS)
    return dict(brier=float(np.mean((y - probability) ** 2)),
                log_loss=float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))))


def grouped_splits(groups, folds):
    mapping = {}
    for group, fold in zip(groups, folds, strict=True):
        if mapping.setdefault(group, fold) != fold:
            raise ValueError(f'Group {group} crosses folds')
    return [(folds != k, folds == k) for k in np.unique(folds)]


def support(y, groups):
    return dict(images=len(y), groups=len(np.unique(groups)), positive_images=int(y.sum()),
                negative_images=int((y == 0).sum()), positive_groups=len(np.unique(groups[y == 1])),
                negative_groups=len(np.unique(groups[y == 0])))


def validate_scores(score, detected):
    if (score.shape != detected.shape or not np.all(np.isin(detected, (0, 1))) or
            not np.all(np.isfinite(score) & (score >= 0) & (score <= 1)) or
            np.any(score[~detected.astype(bool)] != 0)):
        raise ValueError('Invalid score or missing-detection indicator')


def logits(score):
    p = np.clip(score, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def design(score, detected, center, scale):
    return np.column_stack((np.ones(len(score)), np.where(detected, (logits(score) - center) / scale, 0),
                            ~detected))


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def logistic_fit(score, detected, y, c):
    if c <= 0:
        raise ValueError('C must be positive')
    x = logits(score[detected])
    center = float(x.mean()) if len(x) else 0.
    scale = float(x.std()) if len(x) and x.std() > 1e-8 else 1.
    matrix = design(score, detected, center, scale)
    penalty = np.array([0., 1 / c, 1 / c])
    beta = np.array([np.log(y.sum() / (len(y) - y.sum())), 0., 0.])

    def objective(b):
        z = matrix @ b
        return np.sum(np.logaddexp(0, z) - y * z) + .5 * np.dot(penalty, b ** 2)

    for _ in range(80):
        p = sigmoid(matrix @ beta)
        grad = matrix.T @ (p - y) + penalty * beta
        if np.max(np.abs(grad)) < 1e-7:
            break
        hessian = matrix.T @ ((p * (1 - p))[:, None] * matrix) + np.diag(penalty)
        step = np.linalg.solve(hessian, grad)
        if np.max(np.abs(step)) < 1e-10:
            break
        old = objective(beta)
        fraction = 1.
        while objective(beta - fraction * step) > old + 1e-12:
            fraction *= .5
            if fraction < 1e-10:
                raise ArithmeticError('Logistic line search failed')
        beta -= fraction * step
    else:
        raise ArithmeticError('Logistic fit did not converge')
    return dict(method='logistic', center=center, scale=scale, coefficients=beta.tolist(), C=c)


def isotonic_fit(score, detected, y):
    """Weighted PAVA over unique detected scores, followed by linear interpolation."""
    x, indices, counts = np.unique(score[detected], return_inverse=True, return_counts=True)
    if len(x) == 0:
        raise ValueError('Isotonic requires detections')
    positives = np.bincount(indices, weights=y[detected])
    blocks = []
    for i, (pos, n) in enumerate(zip(positives, counts)):
        blocks.append((i, i + 1, pos, n))
        while len(blocks) >= 2:
            left, right = blocks[-2:]
            if left[2] / left[3] <= right[2] / right[3]:
                break
            blocks[-2:] = [(left[0], right[1], left[2] + right[2], left[3] + right[3])]
    levels = np.empty(len(x))
    for start, stop, pos, n in blocks:
        levels[start:stop] = pos / n
    tail = .5 / (int(detected.sum()) + 1)
    levels = np.clip(levels, tail, 1 - tail)
    # Retain endpoints of each plateau; interior equal knots are redundant.
    keep = np.r_[True, np.diff(levels) != 0] | np.r_[np.diff(levels) != 0, True]
    missing = ~detected
    return dict(method='isotonic', x=x[keep].tolist(), p=levels[keep].tolist(),
                missing_probability=float((y[missing].sum() + .5) / (missing.sum() + 1)))


def fit_model(name, score, detected, y, c=.1):
    validate_scores(score, detected)
    detected = detected.astype(bool)
    if not len(y) or score.shape != y.shape or not np.all(np.isin(y, [0, 1])):
        raise ValueError('Training labels must be a nonempty binary vector')
    if name == 'raw':
        return dict(method=name)
    if name == 'prevalence':
        return dict(method=name, probability=float(y.mean()))
    if name == 'logistic':
        if len(np.unique(y)) == 1:
            return dict(method='prevalence', probability=float((y.sum() + .5) / (len(y) + 1)),
                        fallback='single_outcome_training_partition')
        return logistic_fit(score, detected, y, c)
    if name == 'isotonic':
        return isotonic_fit(score, detected, y)
    raise ValueError(f'Unknown method {name}')


def predict(model, score, detected):
    validate_scores(score, detected)
    detected = detected.astype(bool)
    method = model['method']
    if method == 'raw':
        return score.copy()
    if method == 'prevalence':
        return np.full(len(score), model['probability'])
    if method == 'logistic':
        return sigmoid(design(score, detected, model['center'], model['scale']) @ model['coefficients'])
    if method == 'isotonic':
        return np.where(detected, np.interp(score, model['x'], model['p']), model['missing_probability'])
    raise ValueError(f'Unknown method {method}')


def tune_logistic(score, detected, y, groups, folds):
    splits = grouped_splits(groups, folds)
    descriptions = []
    enough = len(splits) >= 2
    for train, assess in splits:
        training, assessment = support(y[train], groups[train]), support(y[assess], groups[assess])
        enough &= all(min(s['positive_groups'], s['negative_groups']) >= 2 for s in (training, assessment))
        descriptions.append(dict(assessment_fold=int(folds[assess][0]), train=training, assess=assessment))
    if not enough:
        return dict(C=.1, strategy='fixed_insufficient_group_support', splits=descriptions)
    candidates = []
    for c in C_GRID:
        p = np.empty(len(y))
        for train, assess in splits:
            model = fit_model('logistic', score[train], detected[train], y[train], c)
            p[assess] = predict(model, score[assess], detected[assess])
        candidates.append(dict(C=c, **proper_scores(y, p)))
    best = min(candidates, key=lambda row: (round(row['brier'] + row['log_loss'], 12), row['C']))
    return dict(C=best['C'], strategy='grouped_cv', candidates=candidates, splits=descriptions)
