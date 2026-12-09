# Implementation verification — December 8, 2026

Base: `cb4f424bb26efc9ca15573aa2a9d6c716b4385b1`. Implementation branch: `feature/interactive-laundry-demo`.

## Demo adapter and UI

`python -m unittest discover -s demo/tests -v`: **32 tests collected; 31 passed, 1 skipped**.

The skipped test is the official checkpoint + released calibration + multiple real photo + recording round-trip test. The team handoff was not available. Real image inference has **not** been verified.

The passing tests cover image decoding, EXIF rotation, invalid files and size limits, multiple uploads, replacing/removing photos, manual metadata, score validation, max-confidence aggregation, calls to the existing calibration function, use of the frozen config and existing planner, missing-evidence guards, color/material constraints, exactly-once assignment, readable load explanations, comparison policies, invalid artifacts/recordings, and UI state invalidation. Synthetic fixtures are test-only; the app has no mock inference mode.

## Existing primary research regression

`PYTHONPATH=code python -m unittest discover -s tests -v`: **87 tests collected; 86 passed, 1 skipped**.

The skipped test requires the external final experiment release. Passing detector-source tests use the repository's existing test fixtures and do not establish official checkpoint inference.

## Supplementary regression

From `experiments/washing_4label`, `python -m unittest discover -s . -p 'test_*.py' -v`: **5 passed**. No supplementary training was performed.

## Runtime and repository checks

- Local verification environment: Python 3.13, Streamlit 1.68.0, NumPy 2.5.5, Pillow 13.0.0, PyYAML 6.0.3. The repository recommends Python 3.11 for reproduction; the added CI workflow uses 3.11.
- Optional detector dependencies installed successfully with binary wheels: Ultralytics 8.4.216, Torch 2.11.0 and Torchvision 0.26.0. No official weights were loaded.
- `python -m pip check`: no broken requirements.
- Streamlit startup and local HTTP service checked. AppTest executed upload and interaction logic. Browser screenshot verification was blocked by the host browser automation environment; visual layout and a timed 60–90-second live run remain to be checked on the presentation computer.
- `git diff --check` passed. All existing tracked research source and frozen files were unchanged; only `demo/` and the separate demo CI workflow were added.

## Remaining preflight

Supply the official `best.pt` and extracted `verified_release/` described in [README.md](README.md), then set `LAUNDRY_TEST_IMAGES` to at least two real care-label photos and run the optional integration test. Check the displayed boxes and five score types, verify the live performance on the presentation machine, and save a genuine replay. Do not present the test fixtures as model predictions or infer physical garment safety from a simulated plan.
