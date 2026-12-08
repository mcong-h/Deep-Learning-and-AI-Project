# Evaluation Module (Historical Proposal)

> **Historical evaluation plan.** Current evaluation code includes [`audit_final_headlines.py`](audit_final_headlines.py), while released measures and denominators are documented in [final results](../../docs/final_results.md) and [the final research audit](../../docs/final_research_audit.md). The items below were originally proposed and are not necessarily implemented or reported.

This module will contain experiment scripts and evaluation metrics.

Planned metrics:
- safety violation rate;
- unsafe-pair rate;
- number of washing loads;
- average load utilization;
- regret relative to the oracle planner.

A key experiment will vary recognition quality / injected prediction noise and compare how deterministic and uncertainty-aware planners degrade.
