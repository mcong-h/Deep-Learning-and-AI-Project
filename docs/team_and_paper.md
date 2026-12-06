# Material compatibility and the Geng reproduction

## Existing team work

The starting point for this audit was local commit `6252957f59d5eed7629a09aba3920a10faee5600` on `codex/care-symbol-baseline`. Git advertised two upstream heads, `main` at `65ecb5300da2ed81e5c85b536c7224b7ff24c8f9` and `docs/research-plan-alignment` at `fde1f56c652b8a6f89e91ebcdf6a9e0291ea6534`. The upstream pull requests list was empty. The public LydiaP10 fork contained an initial scaffold on `main` and `patch-1` and an earlier schema and design notes on `patch-2`. The accessible School Drive project root contained the experiments folder and two baseline documentation files. Unshared work outside these sources remains unverified. [Upstream prototype](https://github.com/mcong-h/Deep-Learning-and-AI-Project/tree/65ecb5300da2ed81e5c85b536c7224b7ff24c8f9/code) · [Research-plan branch](https://github.com/mcong-h/Deep-Learning-and-AI-Project/tree/fde1f56c652b8a6f89e91ebcdf6a9e0291ea6534) · [Fork](https://github.com/LydiaP10/Deep-Learning-and-AI-Project/branches) · [School Drive project](https://drive.google.com/drive/folders/1YGaD9DhaoqoyTrq3uzNr9QhMuF6vCJp9)

| Component | Evidence at the start of Phase 4 | Integration decision |
| --- | --- | --- |
| Geng reproduction and coloring | The literature review identified Figure 6 as a target. The planner directory held a README describing future algorithms. | Reconstruct Table 2 and enumerate colorings in a standalone module. |
| Material compatibility | The training prototype defined seven synthetic forbidden pairs. Five agree with Table 2. Its cotton–wool and rayon–wool prohibitions disagree. It omits seven of the paper's twelve edges. | Retain the eight team material IDs. Use the published matrix for graph constraints. |
| Symbol meanings | The shared schema has fields for maximum temperature, hand washing, delicate cycle, bleach and drying. Its single care-confidence field cannot express separate marginal scores. The prototype treats a 20°C difference in two maxima as a pair conflict. | Preserve the schema and prototype. A program must respect each garment's maximum temperature. The perception extension requires scores for individual symbols. |
| Garment metadata | `build_toy_garments` generates seeded material, color, garment type and synthetic care truth for pair-classifier training. | Reuse the material vocabulary, including `wool` for pure wool. Held-out care truth comes from the frozen image annotations. The toy care fields supply no evidence about these images. |
| Deterministic and uncertainty-aware planning | The shared interface and planned strategies were documented. The executable `CompatibilityMLP` scores pairs under synthetic supervision. No executable load planner, graph solver, or source-derived matrix was present in the reviewed branch trees. | Keep the prototype intact. The extension can call the standalone material rule alongside its program, color and capacity rules. |

## Reproduced result

Geng et al. aggregate 132 garments into eight material types before assigning loads without a machine-capacity limit. Table 2 provides all 28 distinct pair rules. Each forbidden pair defines one edge in an undirected graph. Garments of a single material share a vertex at this stage. The transcribed graph has eight vertices and twelve edges. The article's description of seven vertices and eight edges disagrees with its matrix and eight numbered materials. The matrix is the input to this reproduction. [Geng et al., Table 2 and Figure 6](https://doi.org/10.2166/ws.2025.075)

Depth-first search assigns the materials in published order. It tries existing feasible loads before opening the next numbered load, so each partition is visited once regardless of bucket names. No three-load assignment exists. Silk, cotton linen, polyester and pure wool all conflict pairwise and therefore require four distinct loads. The first four-load solution is the one described for Figure 6. [Geng et al., Figure 6](https://doi.org/10.2166/ws.2025.075)

| Load | Published material IDs | Materials |
| --- | --- | --- |
| 1 | 1, 3, 6 | Cotton, cotton linen, cotton polyester |
| 2 | 2, 8 | Silk, rayon |
| 3 | 4, 7 | Polyester, wool polyester |
| 4 | 5 | Pure wool |

The solver finds **36 distinct minimum-load partitions**. This equals the paper's stated count. Its printed Table 6 contains 36 rows, of which 34 are distinct after bucket renumbering. Rows 4 and 7 give the same groups, as do rows 18 and 29. The generated CSV lists the solver's 36 distinct partitions in search order. Its IDs are independent of the published scheme numbers. The published scheme 26 in Table 7 is among the feasible four-load partitions. The paper selects it using a separate detergent-cost model. This reproduction establishes the material grouping and makes no estimate of detergent, water, or monetary savings. [Geng et al., Tables 6 and 7](https://doi.org/10.2166/ws.2025.075)

## Reproduction and planner interface

From the repository root, run the following commands using the project Python environment.

```sh
python -m unittest discover -s tests -p test_paper_reproduction.py
python code/planning/paper_reproduction.py --output ../final_experiment/paper --figure
```

The output directory contains the symmetric matrix (`material_compatibility.csv`, 1 means permitted), all optimum partitions (`optimal_colorings.csv`) and the minimum-load certificate and source information (`reproduction.json`). The optional figure writes the conflict graph with loads indicated by vertex color and the adjacent membership list, in PNG and vector PDF formats.

Import `MATERIALS` and `material_compatible(left, right)` from `planning.paper_reproduction` with `code/` on the Python path. Inputs are lowercase identifiers in `MATERIALS`. Unknown materials raise `ValueError`. The module has no dependency on detector outputs, labels or thresholds. Its matrix describes a published experimental model. Applying it to hypothetical garment collections is a downstream assumption.
