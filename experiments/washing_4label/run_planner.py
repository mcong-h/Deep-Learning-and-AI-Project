"""Photo-level illustrative four-label planning comparison.

Input CSV: image_path + 4 ground-truth labels + raw_*/cal_* probabilities.
No claims of physical garment safety or learned probability of damage.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from common import LABELS
from planner_core import allowed_programs, group_candidates, select_candidate


def plan(frame, method, *, capacity, risk_limit, evidence_limit, thresholds):
    decisions, grouped = [], []
    for i, row in frame.reset_index(drop=True).iterrows():
        identifier = str(i)
        truth = {key: bool(int(row[key])) for key in LABELS}
        truth_eligible = bool(allowed_programs(truth))
        if method == "oracle":
            programs, reason = allowed_programs(truth), "ground-truth-four-labels"
        elif method == "deterministic":
            label = max(LABELS, key=lambda k: float(row["raw_" + k]))
            programs = allowed_programs({label: True})
            reason = "top-label-only"
        else:
            prefix = "cal_" if method == "calibrated" else "raw_"
            probs = {key: float(row[prefix + key]) for key in LABELS}
            programs, reason = select_candidate(
                probs, risk_limit=risk_limit, evidence_limit=evidence_limit,
                temperature_thresholds=thresholds)
        accepted = bool(programs)
        if accepted:
            grouped.append((identifier, programs))
        decisions.append({
            "garment_id": identifier, "image_path": str(row["image_path"]),
            "decision": "machine_wash_candidate" if accepted else "manual_review",
            "reason": reason, "truth_machine_candidate": truth_eligible,
            "false_accept_under_4label_rules": accepted and not truth_eligible,
        })
    loads = group_candidates(grouped, capacity=capacity)
    accepted = len(grouped)
    unsafe = sum(item["false_accept_under_4label_rules"] for item in decisions)
    metrics = {
        "method": method, "n_images": len(frame),
        "automatic_candidates": accepted, "manual_reviews": len(frame)-accepted,
        "manual_review_rate": (len(frame)-accepted)/len(frame) if len(frame) else None,
        "loads": len(loads),
        "unsafe_eligibility_count_under_4label_rules": unsafe,
        "unsafe_eligibility_rate_among_candidates": unsafe/accepted if accepted else None,
        "load_utilization": accepted/(capacity*len(loads)) if loads else None,
        "conflict_graph_edges": 0,
        "NOTE": "Simplified four-label eligibility simulation, not real-life garment safety",
    }
    return metrics, loads, decisions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--thresholds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--capacity", type=int, default=4)
    p.add_argument("--risk-limit", type=float, default=0.20)
    p.add_argument("--evidence-limit", type=float, default=0.50)
    a = p.parse_args()

    frame = pd.read_csv(a.predictions)
    required = set(["image_path"] + LABELS +
                   [prefix+key for prefix in ("raw_", "cal_") for key in LABELS])
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"Missing prediction columns: {missing}")
    thresholds = json.loads(Path(a.thresholds).read_text())
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for method in ("oracle", "deterministic", "raw", "calibrated"):
        metrics, loads, decisions = plan(
            frame, method, capacity=a.capacity, risk_limit=a.risk_limit,
            evidence_limit=a.evidence_limit, thresholds=thresholds)
        summaries.append(metrics)
        (out / f"loads_{method}.json").write_text(json.dumps(loads, indent=2))
        pd.DataFrame(decisions).to_csv(out / f"decisions_{method}.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "planning_comparison.csv", index=False)
    print(pd.DataFrame(summaries)[[
        "method", "automatic_candidates", "manual_reviews", "loads",
        "unsafe_eligibility_count_under_4label_rules"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
