"""Reproduce the eight-material graph of Geng et al., doi:10.2166/ws.2025.075."""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

# IDs follow code/dataset.py. Order follows the columns of Table 2 (1 through 8).
MATERIALS = (
    "cotton", "silk", "cotton_linen", "polyester",
    "wool", "cotton_polyester", "wool_polyester", "rayon",
)
# Table 2 marks these and only these unordered pairs with a cross.
EDGES = frozenset({
    (1, 2), (1, 7), (1, 8),
    (2, 3), (2, 4), (2, 5), (2, 6), (2, 7),
    (3, 4), (3, 5), (4, 5), (5, 6),
})


def material_compatible(left: str, right: str) -> bool:
    """Whether two known material IDs permit mixing in the paper's model."""
    try:
        first, second = MATERIALS.index(left) + 1, MATERIALS.index(right) + 1
    except ValueError as exc:
        raise ValueError(f"Unknown material in pair {(left, right)}") from exc
    return (min(first, second), max(first, second)) not in EDGES


def canonical_colorings(max_loads: int) -> list[tuple[int, ...]]:
    """Enumerate feasible partitions up to max_loads, numbering loads on first use."""
    plans = []
    assignments = []

    def visit() -> None:
        vertex = len(assignments) + 1
        if vertex > len(MATERIALS):
            plans.append(tuple(assignments))
            return
        forbidden = {
            assignments[other - 1] for other in range(1, vertex)
            if (other, vertex) in EDGES
        }
        largest = min(max_loads, max(assignments, default=0) + 1)
        for load in range(1, largest + 1):
            if load not in forbidden:
                assignments.append(load)
                visit()
                assignments.pop()

    visit()
    return plans


def write_results(output: Path) -> None:
    """Write the matrix, exact solutions and an independently checkable certificate."""
    output.mkdir(parents=True, exist_ok=True)
    for minimum in range(1, len(MATERIALS) + 1):
        plans = canonical_colorings(minimum)
        if plans:
            break
    with (output / "material_compatibility.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("material", *MATERIALS))
        for left in MATERIALS:
            writer.writerow((left, *(int(material_compatible(left, right)) for right in MATERIALS)))
    with (output / "optimal_colorings.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("canonical_id", *MATERIALS))
        for number, plan in enumerate(plans, start=1):
            writer.writerow((number, *plan))

    vertices = range(1, len(MATERIALS) + 1)
    clique = next(group for group in combinations(vertices, minimum)
                  if all(edge in EDGES for edge in combinations(group, 2)))
    figure6 = (1, 2, 1, 3, 4, 1, 3, 2)
    summary = {
        "source": "https://doi.org/10.2166/ws.2025.075",
        "source_sections": ["Table 2", "Figure 6 and accompanying text", "Tables 6 and 7"],
        "materials_in_paper_order": MATERIALS,
        "incompatible_pairs_1_based": sorted(EDGES),
        "minimum_loads_without_capacity_limit": minimum,
        "lower_bound_clique_1_based": clique,
        "number_of_distinct_optimal_partitions": len(plans),
        "figure_6_groups_1_based": [[index for index, label in enumerate(figure6, 1) if label == load]
                                    for load in range(1, minimum + 1)],
        "figure_6_coloring_recovered": figure6 in plans,
        "figure_6_coloring_first_in_search": figure6 == plans[0],
        "table_7_scheme_26_feasible": (1, 2, 3, 1, 4, 1, 4, 4) in plans,
        "scope": "Material grouping only, before capacity, chemical or monetary cost optimization.",
    }
    (output / "reproduction.json").write_text(json.dumps(summary, indent=2) + "\n")


def write_figure(output: Path, plan: tuple[int, ...]) -> None:
    """Draw the deterministic solution; positions carry no garment attributes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = {1: (0.63, 1.84), 2: (1.57, 1.24), 3: (3.75, 2.27),
                 4: (3.75, 0.17), 5: (3.09, 1.27), 6: (2.71, 0.94),
                 7: (0.63, 0.67), 8: (0.05, 2.26)}
    ink = "#162a39"
    colors = ("#216a99", "#9c441e", "#247157", "#735199")
    names = [material.replace("_", " ") for material in MATERIALS]
    names[MATERIALS.index("wool")] = "pure wool"
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.045, right=0.975, top=0.76, bottom=0.14, wspace=0.12)
    fig.text(0.045, 0.905, "Four loads suffice for eight materials",
             fontsize=22, weight="bold", color=ink)
    fig.text(0.045, 0.823, "An edge joins two materials that the published matrix prohibits washing together.",
             fontsize=11, color=ink)
    graph, legend = axes
    for first, second in sorted(EDGES):
        x, y = zip(positions[first], positions[second])
        graph.plot(x, y, color="#738693", linewidth=1.4, zorder=0)
    for node, (x, y) in positions.items():
        graph.scatter([x], [y], s=590, color=colors[plan[node - 1] - 1], edgecolor="white", linewidth=1.6)
        graph.text(x, y, str(node), color="white", ha="center", va="center", weight="bold", fontsize=12)
    graph.set(xlim=(-0.22, 4.05), ylim=(-0.08, 2.52), aspect="equal")
    for load, color in enumerate(colors, 1):
        y = 0.9 - (load - 1) * 0.235
        members = [i for i, group in enumerate(plan, 1) if group == load]
        legend.text(0.03, y, f"Load {load}", weight="bold", fontsize=13, color=color)
        legend.text(0.03, y - 0.095, ", ".join(f"{i} {names[i - 1]}" for i in members),
                    fontsize=10.4, color=ink)
    for ax in axes:
        ax.axis("off")
    fig.text(0.045, 0.048, "Reconstruction from Geng et al. (2025), Table 2 and Figure 6   ·   doi:10.2166/ws.2025.075",
             color="#485d69", fontsize=9)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"material_graph.{extension}", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figure", action="store_true", help="Also render a PDF and PNG with matplotlib.")
    args = parser.parse_args()
    write_results(args.output)
    if args.figure:
        write_figure(args.output, canonical_colorings(4)[0])
