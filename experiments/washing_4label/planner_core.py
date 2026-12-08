"""Small four-label laundry eligibility and capacity-constrained grouping prototype.

Not a real-world safety check: no color/material/cycle/washing-damage ground truth.
"""
from __future__ import annotations

from typing import Iterable

LABELS = ("30C", "40C", "hand_wash", "DN_wash")


def allowed_programs(tags: dict[str, bool]) -> set[int]:
    """Return possible machine-wash temperatures under intentionally limited rules."""
    if tags.get("hand_wash", False) or tags.get("DN_wash", False):
        return set()
    choices: set[int] = set()
    if tags.get("30C", False):
        choices.add(30)
    if tags.get("40C", False):
        choices.update((30, 40) if not tags.get("30C", False) else (30,))
    return choices


def select_candidate(
    probs: dict[str, float],
    *,
    risk_limit: float = 0.20,
    evidence_limit: float = 0.50,
    temperature_thresholds: dict[str, float] | None = None,
) -> tuple[set[int], str]:
    """Screen predictions; max safety score is a *heuristic*, not damage probability."""
    if any(k not in probs for k in LABELS):
        return set(), "manual-missing-predictions"
    if max(float(probs["hand_wash"]), float(probs["DN_wash"])) > risk_limit:
        return set(), "manual-risk-signal"
    t = temperature_thresholds or {"30C": 0.5, "40C": 0.5}
    if max(float(probs["30C"]), float(probs["40C"])) < evidence_limit:
        return set(), "manual-no-confident-wash-program"
    choices = {k: float(probs[k]) >= float(t[k]) for k in ("30C", "40C")}
    programs = allowed_programs(choices)
    return (programs, "candidate") if programs else (set(), "manual-no-supported-program")


def group_candidates(
    records: Iterable[tuple[str, set[int]]], capacity: int = 4
) -> list[dict]:
    """Greedy grouping with common-program intersection and capacity constraints."""
    if capacity < 1:
        raise ValueError("capacity must be positive")
    batches: list[dict] = []
    seen: set[str] = set()
    for garment_id, programs in records:
        if garment_id in seen:
            raise ValueError("duplicate garment id")
        seen.add(garment_id)
        if not programs:
            raise ValueError("manual-review garment must not enter grouping")
        for batch in batches:
            common = batch["allowed_programs"] & programs
            if len(batch["garment_ids"]) < capacity and common:
                batch["garment_ids"].append(garment_id)
                batch["allowed_programs"] = common
                break
        else:
            batches.append({"garment_ids": [garment_id], "allowed_programs": set(programs)})
    return [
        {"garment_ids": b["garment_ids"], "program_C": min(b["allowed_programs"])}
        for b in batches
    ]
