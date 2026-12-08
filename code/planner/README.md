# Planner Module (Historical Proposal)

> **Historical planning placeholder, not the implemented final solver.** The primary YOLO-linked material/color/program optimizer and exact basket packing are implemented in [`code/planning/`](../planning/) and described in [the frozen protocol](../../docs/planner_protocol.md). The supplementary ResNet18 simplified capacity grouping is in [`experiments/washing_4label/`](../../experiments/washing_4label/). The original plan below is retained for development history.

This module will contain the laundry grouping algorithms.

Planned methods:
1. color-only heuristic;
2. deterministic top-1 planner;
3. deterministic full-constraint planner;
4. uncertainty-aware planner;
5. oracle planner using ground-truth attributes.

All planners should consume structured `GarmentProfile` objects from `code/schema.py`.

The uncertainty-aware planner is the main proposed method. Its purpose is to make more conservative decisions when one or more garment attributes have low confidence.
