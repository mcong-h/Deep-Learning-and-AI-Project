"""Validation-frozen wash planning for small simulated collections.

Run as PYTHONPATH=code python -m planning.garment_planner --help.
The exact partitioner accepts per-class marginals; it never reads images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Collection, Mapping, Sequence

from .paper_reproduction import MATERIALS, material_compatible


CARE_CLASSES = ("30C", "40C", "DN_bleach", "DN_wash", "hand_wash")
METHODS = ("hard", "selective", "raw", "calibrated", "oracle", "prevalence")
CAPACITY = 6
TOLERANCES = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95)
DELICATES = {"silk", "wool", "wool_polyester", "rayon"}
OPERATING_CENTS = {30: 100, 40: 109, 50: 120}
VALIDATION_SHA = "346a4ad94e4af5136e2fd8ab82eacc0ce02f9da4ee3ebd29d6476c8bff52a76e"
OOF_SHA = "22c03a9ea5d6ff6d8c78be6f1c27fad3ef38c4873e6a93ecebc7a34a16c6ef36"


@dataclass(frozen=True)
class Program:
    temp: int
    bleach: bool


PROGRAMS = tuple(Program(temp, bleach) for temp in (30, 40, 50) for bleach in (False, True))


@dataclass(frozen=True)
class Garment:
    garment_id: str
    material: str
    color: str
    preferred_temp: int
    prefer_bleach: bool
    raw: Mapping[str, float]
    calibrated: Mapping[str, float]
    truth: Collection[str]

    def __post_init__(self):
        if self.material not in MATERIALS or self.color not in {"white", "light", "dark"}:
            raise ValueError("unknown simulated metadata")
        if self.preferred_temp not in OPERATING_CENTS or self.prefer_bleach and self.color != "white":
            raise ValueError("invalid simulated wash preference")
        for scores in (self.raw, self.calibrated):
            if any(name not in scores or not 0 <= scores[name] <= 1 for name in CARE_CLASSES):
                raise ValueError("all five finite care scores are required")


@dataclass(frozen=True)
class Load:
    program: Program
    garment_ids: tuple[str, ...]


@dataclass
class Plan:
    loads: list[Load]
    deferred: dict[str, str]


def _program_cents(program: Program) -> int:
    return OPERATING_CENTS[program.temp] + 8 * program.bleach


def program_cost(program: Program) -> float:
    return _program_cents(program) / 100


def _preference_cents(garment: Garment, program: Program) -> int:
    return 2 * max(0, garment.preferred_temp - program.temp) + 25 * (
        garment.prefer_bleach and not program.bleach)


def preference_cost(garment: Garment, program: Program) -> float:
    return _preference_cents(garment, program) / 100


def violation_symbols(truth: Collection[str], program: Program) -> tuple[str, ...]:
    """Distinct annotated restrictions breached by assigning this machine program."""
    return tuple(name for name in _exposures(program) if name in truth)


@lru_cache(maxsize=None)
def _exposures(program: Program) -> tuple[str, ...]:
    classes = ["DN_wash", "hand_wash"]
    if program.temp > 30:
        classes.append("30C")
    if program.temp > 40:
        classes.append("40C")
    if program.bleach:
        classes.append("DN_bleach")
    return tuple(classes)


def _eligible(g: Garment, method: str, config: dict, tolerance: float):
    image_based = method in {"hard", "selective", "raw", "calibrated"}
    if image_based and not any(g.raw[name] > 0 for name in CARE_CLASSES):
        return (), "no_wash_evidence"
    candidates = PROGRAMS
    if g.material in DELICATES or image_based and g.raw["30C"] == g.raw["40C"] == 0:
        candidates = (Program(30, False),)
    if g.color != "white" or image_based and g.raw["DN_bleach"] == 0:
        candidates = tuple(p for p in candidates if not p.bleach)

    if method == "oracle":
        return tuple(p for p in candidates if not violation_symbols(g.truth, p)), "label_exclusion"
    if method in {"hard", "selective"}:
        thresholds = config["hard_thresholds"]
        positive = {k for k in CARE_CLASSES if g.raw[k] >= thresholds[k]}
        if method == "selective":
            near = {k for k in CARE_CLASSES
                    if g.raw[k] > 0 and abs(g.raw[k] - thresholds[k]) <= config["selective_margins"][k]}
            # Review if ambiguity can change whether any candidate is allowed.
            for p in candidates:
                exposure = set(_exposures(p))
                if exposure & near and not exposure & (positive - near):
                    return (), "ambiguous_action"
        return tuple(p for p in candidates if not violation_symbols(positive, p)), "predicted_exclusion"

    scores = {"raw": g.raw, "calibrated": g.calibrated, "prevalence": config["prevalence"]}[method]
    eligible = []
    for p in candidates:
        risk = min(1.0, math.fsum(scores[name] for name in _exposures(p)))
        if risk <= tolerance:
            eligible.append(p)
    return tuple(eligible), "risk_exceeds_tolerance"


def _pack(garments: list[Garment], eligible: dict[str, tuple[Program, ...]]) -> list[Load]:
    """Exact weighted set partition, solved independently within one color."""
    # All singleton feasible sets were checked. Precompute feasible subsets
    # and their cheapest common program before minimizing over partitions.
    n = len(garments)
    proposals = defaultdict(list)
    for size in range(1, min(n, CAPACITY) + 1):
        for members in combinations(range(n), size):
            if any(not material_compatible(garments[i].material, garments[j].material)
                   for i, j in combinations(members, 2)):
                continue
            options = set.intersection(*(set(eligible[garments[i].garment_id]) for i in members))
            if not options:
                continue
            def load_key(p):
                cents = _program_cents(p) + sum(_preference_cents(garments[i], p) for i in members)
                return cents, p.temp, p.bleach
            program = min(options, key=load_key)
            cents = load_key(program)[0]
            mask = sum(1 << i for i in members)
            proposals[members[0]].append((mask, cents, program, members))

    @lru_cache(maxsize=None)
    def best(remaining):
        if not remaining:
            return 0, 0, ()
        first = (remaining & -remaining).bit_length() - 1
        result = None
        for mask, cents, program, members in proposals[first]:
            if mask & remaining != mask:
                continue
            tail_cost, tail_count, tail = best(remaining ^ mask)
            key = (cents + tail_cost, 1 + tail_count)
            if result is None or key < result[:2]:
                result = (*key, ((program, members),) + tail)
        return result

    _, _, assignments = best((1 << n) - 1)
    return [Load(program, tuple(garments[i].garment_id for i in members))
            for program, members in assignments]


def plan_basket(garments: Sequence[Garment], method: str, config: dict,
                tolerance: float | None = None) -> Plan:
    """Route every item exactly once, to a feasible machine load or deferred care."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if len({g.garment_id for g in garments}) != len(garments):
        raise ValueError("repeated garment ID in basket")
    tau = config["main_tolerance"] if tolerance is None else tolerance
    if not 0 <= tau < 1:
        raise ValueError("risk tolerance must be in [0,1)")
    by_color = defaultdict(list)
    eligible, deferred = {}, {}
    for garment in sorted(garments, key=lambda g: g.garment_id):
        options, reason = _eligible(garment, method, config, tau)
        if options:
            eligible[garment.garment_id] = options
            by_color[garment.color].append(garment)
        else:
            deferred[garment.garment_id] = reason
    loads = [load for color in sorted(by_color) for load in _pack(by_color[color], eligible)]
    return Plan(loads, deferred)


def _hard_and_margin(records):
    """Source-equal weighted F1; exact-score decisions, ties toward lower threshold."""
    by_score = defaultdict(lambda: [0.0, 0.0])
    for score, label, weight in records:
        by_score[score][label] += weight
    total_pos = sum(pos for _, pos in by_score.values())
    tp = fp = 0.0
    best_f1, threshold = -1.0, None
    for score in sorted((s for s in by_score if s > 0), reverse=True):
        neg, pos = by_score[score]
        tp += pos
        fp += neg
        f1 = 2 * tp / (tp + fp + total_pos)
        if f1 >= best_f1 - 1e-12:
            best_f1, threshold = f1, score
    if threshold is None:
        raise ValueError("no detected validation examples")
    distances = sorted((abs(score - threshold), pos + neg)
                       for score, (neg, pos) in by_score.items() if score > 0)
    target = sum(weight for _, weight in distances) * 0.10
    cumulative = 0.0
    for margin, weight in distances:
        cumulative += weight
        if cumulative >= target:
            return threshold, margin


def _validate_digest(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"validation input digest differs: {path} ({actual})")


def select_config(validation_table: Path, validation_oof: Path) -> dict:
    """Choose planner settings from the pinned official validation data only."""
    _validate_digest(validation_table, VALIDATION_SHA)
    _validate_digest(validation_oof, OOF_SHA)
    observations, groups = defaultdict(dict), {}
    with validation_table.open(newline="") as f:
        for row in csv.DictReader(f):
            name, image = row["class_name"], row["image_id"]
            if name in CARE_CLASSES:
                observations[image][name] = (float(row["score"]), int(row["y"]))
                groups[image] = row["allocation_group_id"]
    group_size = Counter(groups.values())
    weights = {image: 1 / group_size[group] for image, group in groups.items()}
    hard, margins, prevalence = {}, {}, {}
    for name in CARE_CLASSES:
        records = [(*obs[name], weights[image]) for image, obs in observations.items()]
        hard[name], margins[name] = _hard_and_margin(records)
        # Full validation image prevalence matches the released DN_bleach constant.
        prevalence[name] = sum(label for _, label, _ in records) / len(records)

    oof = defaultdict(dict)
    secondary = ("DN_wash", "hand_wash")
    with validation_oof.open(newline="") as f:
        for row in csv.DictReader(f):
            name, image = row["class_name"], row["image_id"]
            if row["method"] == "raw" and name in secondary:
                score = float(row["probability"])
                if (score, int(row["y"])) != observations[image][name]:
                    raise ValueError("OOF secondary observations differ from validation table")
                oof[image][name] = score
    if set(oof) != set(observations) or any(set(scores) != set(secondary) for scores in oof.values()):
        raise ValueError("incomplete OOF secondary coverage")
    metrics = []
    for tau in TOLERANCES:
        correct, totals = [0., 0.], [0., 0.]
        for image, scores in oof.items():
            true_special = any(observations[image][k][1] for k in secondary)
            defer = math.fsum(scores.values()) > tau
            weight = weights[image]
            totals[true_special] += weight
            correct[true_special] += weight * (defer == true_special)
        metrics.append((tau, sum(c / t for c, t in zip(correct, totals)) / 2))
    main_tau = max(metrics, key=lambda entry: (entry[1], -entry[0]))[0]
    return dict(schema_version=1, validation_images=len(groups), validation_groups=len(group_size),
                inputs_sha256=dict(validation_image_class=VALIDATION_SHA, validation_calibrated_oof=OOF_SHA),
                hard_thresholds=hard, selective_margins=margins, prevalence=prevalence,
                tolerance_grid=list(TOLERANCES), main_tolerance=main_tau,
                validation_operating_points=[dict(tolerance=t, balanced_accuracy=b) for t, b in metrics])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    tune = sub.add_parser("freeze", help="derive configuration from the pinned validation files")
    tune.add_argument("--validation-table", type=Path, required=True)
    tune.add_argument("--validation-oof", type=Path, required=True)
    tune.add_argument("--output", type=Path, required=True)
    plan = sub.add_parser("plan", help="plan one JSON list of garments using a frozen config")
    plan.add_argument("--basket", type=Path, required=True)
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--method", required=True, choices=METHODS)
    plan.add_argument("--tolerance", type=float)
    args = parser.parse_args()
    if args.action == "freeze":
        result = select_config(args.validation_table, args.validation_oof)
        payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.output.exists() and args.output.read_text() != payload:
            raise ValueError("refusing to replace a different frozen configuration")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not args.output.exists():
            args.output.write_text(payload)
    else:
        basket = [Garment(**item) for item in json.loads(args.basket.read_text())]
        result = plan_basket(basket, args.method, json.loads(args.config.read_text()), args.tolerance)
        print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
