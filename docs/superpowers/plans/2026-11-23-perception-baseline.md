# Care-symbol detection baseline implementation plan

Goal: audit Laundry Symbols v1 and implement reproducible YOLOv8n training, test evaluation, confidence export, and error analysis. No training, planners, calibration, UI, material/color inference, or performance claims in this pass.

The user-provided implementation prompt is the accepted design. Existing project documentation is preserved; supplied research documents are retained as context and their broader scope does not expand this task.

Architecture: four CLI entry points in code/perception, a shared dataset module for strict YOLO parsing and portable path resolution, and a pure matching/export module. Only Ultralytics, PyYAML and Pillow are direct runtime dependencies. Built-in unittest supplies verification.

- [x] Inspect every split, annotation, image, and cross-split duplicate/source identifier before model code.
- [x] Add failing tests for annotation validation, Roboflow path fallback, missing pairs, source overlap, and exact duplicates.
- [x] Implement dataset audit; save all 49 class counts, issues, manifest, and split-leakage details.
- [x] Add failing tests for confidence-ordered one-to-one class/IoU matching, duplicate predictions, empty predictions, and per-image score maxima.
- [x] Implement training dry run and audit gate; load yolov8n.pt only in explicit real training mode.
- [x] Implement held-out test evaluation with absent-class metrics left undefined and explicit GT counts.
- [x] Implement streamed test detection, GT, score, matching, metadata, and qualitative exports. No synthetic model results in research outputs.
- [x] Document commands, dataset attribution, score semantics, audit caveats, and first configuration; append ignore rules and minimal requirements.
- [x] Run full audit, unit tests, CLI help, train dry run, and a synthetic checkpoint integration smoke test without training or model-performance claims.
- [x] Review code, fix findings, verify documentation preservation and ignore behavior, and deliver first-pass summary.

Validation: use synthetic fixtures only in temporary directories for matching and export tests. Real data audit is the source for counts. A randomly initialized local 49-class checkpoint may validate API compatibility on tiny synthetic images, clearly marked as smoke-only and excluded from final results. Never fit a model in this task.

Dataset-driven addition: explicitly prepare mixed polygon/box annotations as detection boxes in a separate ignored directory. Record semantic class/text inconsistencies without relabeling. The first pass stops before training or remote publication.
