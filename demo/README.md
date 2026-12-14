# AI Laundry Load Planner

A local Streamlit classroom demo of the **existing YOLOv8n → frozen calibration → exact garment planner** pipeline. One care-label photo represents one garment. Material, color and cleaning preferences are manual inputs.

**Current verification boundary:** the UI and planner integration are testable without model assets. The official checkpoint and calibration release were not available during implementation. **Real photo inference, official calibration application and a genuine recorded-inference round trip have not yet been executed.** The app blocks Analyze until the official assets are supplied and verified. It contains no sample predictions or fallback classifier. Synthetic fixtures exist only in tests.

## Start locally

From the repository root, preferably with Python 3.11:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open <http://localhost:8501>. Without weights, upload previews, metadata entry, error handling and the UI work; inference and planning from new photos remain disabled. No existing scientific output is modified.

For live image inference, additionally install the project's pinned detector dependencies:

```sh
python -m pip install -r demo/requirements-inference.txt
```

On a platform where pip tries to compile OpenCV from source, install a compatible **binary wheel** first, or use a supported Python/OS combination. The demo itself needs no GPU. Its initial backend is CPU/FP32 only. Historical CUDA parity evidence does not establish bitwise equivalence for every new machine or dependency version; actual runtime versions are recorded.

## Official files to obtain

See the repository's [frozen reproduction instructions](../docs/reproduce_final.md). There is no public GitHub release containing weights.

1. From the [team experiment Drive folder](https://drive.google.com/drive/folders/1tCrgmRkfuqu_Imz1VpS-z1uClRqSiVLJ), obtain `runs/laundry_yolov8n_clean_baseline/weights/best.pt`.
2. Download [phase3c_heldout_20261206T181143Z.zip](https://drive.google.com/file/d/1GpDCtLBnMCdyTIdqWqJEPVKnLeRDHoZ5/view). Extract `verified_release/` intact. Team Drive access may require signing in; the app does not download or authenticate to Drive.

Required layout (keep outside Git, for example under the ignored `demo/assets/`):

```text
demo/assets/
  best.pt
  verified_release/
    frozen_calibration/
      fitted_calibrators.json
      calibration_release.json
    parity/
      parity_result.json
      box_differences.csv
      image_class_differences.csv
```

Paste the two paths in **Demo setup**, or set environment variables before launch:

```sh
export LAUNDRY_CHECKPOINT="/absolute/path/to/best.pt"
export LAUNDRY_RELEASE_DIR="/absolute/path/to/verified_release"
python -m streamlit run demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Click **Verify artifacts & load model** once before presenting. It checks file hashes, released calibration readiness, parity evidence and the 49-class vocabulary, then actually loads the checkpoint. Loading alone is not an inference test.

| Asset | Expected SHA-256 |
|---|---|
| Official `best.pt` | `d380d73cd260b399ebe0698102a22cda8fa9170f2ece2b248009aec30ef6e3e9` |
| Released `fitted_calibrators.json` | `96090aa5ecc9005ded38b6c8ba7b8b16308ef9f68714f953624ff54a97c6af12` |
| `calibration_release.json` | `4d1a7bfa03ed6fcbc542f0c32cf52a79edfea5f6712e1b3ccea1651c93505fec` |
| Repository `planner_config.json` | `348667d06a3c586ba713748d33a690d9a70bfdd10911a781fb743c6030493d12` |

The app reuses the registered hashes in the existing research code. It rejects a generic pretrained model, a ResNet checkpoint, an unfrozen fit or altered planner configuration. Do not change these hashes to make a different artifact pass.

## Classroom workflow: about 60 seconds after preflight

Prepare three or four actual label photos and load the model before the presentation. Measure inference time on the actual presentation computer first; no latency claim is made before that test.

1. **0–15 seconds:** show uploaded photos and checked material/color/preference inputs. Explain that metadata is entered manually.
2. **15–30 seconds:** click **Analyze Care Labels**. The Evidence step shows actual detector suggestions. Expand one five-score table if useful.
3. **30–50 seconds:** click **Generate Laundry Plan**. Show common programs and any review recommendations. The existing solver checks all members' eligibility and exactly partitions compatible garments.
4. **50–60 seconds:** explain one load or deferral. State that this is a research decision model, not demonstrated physical garment safety.

Main interactions stay on one page with three compact step views. The upload widget's **×** removes a photo; add its replacement afterward. Any image change invalidates prior analysis. Metadata changes preserve image analysis but invalidate the old plan. A failed analysis cannot leave a stale plan visible. Photos are decoded with EXIF orientation; JPEG, PNG and WebP are supported, at most six files, 12 MB and 24 megapixels each. Convert HEIC to JPEG first. A phone can supply photos using its normal file picker when accessing the app; the default loopback address is for this computer only. To use another device on your trusted local network, launch with `--server.address 0.0.0.0` and open the computer's local IP and port 8501. There is no authentication or public hosting, so do not expose it to the internet.

## Recorded inference fallback

After successful real analysis and planning, click **Save inference replay**. Keep the JSON locally. Switch to **Recorded inference**, upload that file and generate the plan. The detector does not run in replay mode. Original photo bytes, recorded detections, scores, versions and provenance are included; the UI prominently labels the replay and timestamp. Planning is recomputed from the current manual metadata.

Replay verifies photo hashes, class-wise maxima, the exact released calibration bundle and calibration recomputation. It requires the same adapter/source fingerprint and frozen settings. Recordings are local, unsigned files: integrity checks are not a proof that a malicious author ran the detector. Re-record after changing adapter or planner code. There is no bundled replay because no genuine inference was available at implementation time. A screen recording of a validated live session is also suitable for presentation; label it as prerecorded.

Photos and observations are held in the Streamlit session, not written to research output folders or a shared prediction cache. Downloading a replay intentionally saves the original photographs. Keep private images, handoff ZIPs, checkpoints and recordings out of Git. `demo/assets/`, `demo/recordings/`, runtime files and image files in `demo/` are ignored.

## How the integration preserves the research

- `runtime_utils.load_checkpoint` loads the official model and verifies its task/vocabulary. The same `fp32_arguments`, seed initialization and NMS timeout guard are reused. Prediction uses CPU, image size 640, confidence floor 0.001, class-aware NMS IoU 0.7, maximum 1,000 detections, batch 1, no augmentation. A timeout or detection cap blocks the result.
- `detection_analysis.symbol_scores` computes the maximum retained confidence per class. Boxes are not independent garments. Five planning classes are shown first; prominent suggestions/boxes use a separate display-only cutoff of 0.25. Every retained box still contributes to score aggregation.
- `calibration_models.predict` applies the frozen logistic models for `30C` and `40C`, the constant validation prevalence for `DN_bleach`, and unchanged raw secondary scores. No fitting or substitute calibration formula is introduced. Missingness uses retained raw scores, not nonzero calibrated estimates.
- The existing batch `predict_detector.py` and `calibration_apply.py` command-line workflows verify fixed evaluation datasets/exports. They cannot directly accept arbitrary uploads. This adapter reuses their lower-level functions with the same released assets and inference settings, without requiring labels or changing the evaluation commands.
- `Garment` receives the manual fields and the five raw/selected scores; its required `truth` field is always empty. Only `raw` and `calibrated` policies are exposed. No oracle, annotation lookup, new performance metrics or evaluation outcomes are generated for uploads.
- `plan_basket` uses the unchanged frozen tolerance 0.10, paper material graph, color groups, capacity six, program choices and simulated preference costs. No-evidence and absent-temperature/bleach guards are retained. Each garment is checked to appear exactly once in a load or deferral.
- Explanations check actual load compatibility, program eligibility and per-member score contributions using the same planner helpers. Private helper calls are intentional; tests guard against interface drift without modifying the core API.
- Risk sums are mixed empirical decision indices, not guaranteed probabilities of garment damage. Material rules, 50°C program selection and cost trade-offs are simulation assumptions. Calibration does not necessarily improve each basket; the published fixed cold-program control reproduced the main calibrated result when deferrals were matched.

## Verification

```sh
python -m unittest discover -s demo/tests -v
PYTHONPATH=code python -m unittest discover -s tests -v
```

Tests cover upload decoding/limits/rotation, official-artifact rejection, score aggregation, calibration dispatch, planner metadata and missingness rules, exactly-once assignment, load explanations, raw/calibrated comparison and UI state invalidation. Synthetic scores are confined to tests and are not inference verification. The optional end-to-end test is skipped explicitly unless all three variables are set:

```sh
export LAUNDRY_CHECKPOINT="/absolute/path/to/best.pt"
export LAUNDRY_RELEASE_DIR="/absolute/path/to/verified_release"
# At least two real photos; colon-separated on macOS/Linux, semicolon on Windows.
export LAUNDRY_TEST_IMAGES="/absolute/path/label1.jpg:/absolute/path/label2.jpg"
python -m unittest discover -s demo/tests -p test_adapter.py -v
```

That test loads the actual model, analyzes the photos, applies the released calibration, calls the exact planner, exports a recording, reimports it and checks identical plans. It also rejects altered photo provenance. Run it and a timed browser walkthrough before claiming end-to-end image inference works.

## Files and scope

`app.py` is the application entry point. `adapter.py` is the integration layer. `tests/` covers the adapter and Streamlit state. Requirements are split so the UI can be installed without the detector. A separate `.github/workflows/demo.yml` runs the data-free checks. The original perception/planning implementation and all frozen research artifacts remain unchanged.

Initial repository inspection: main commit `cb4f424bb26efc9ca15573aa2a9d6c716b4385b1`. No reusable HTML interactive replay or official model/calibration assets were present in that checkout. The presentation was used as background; no slides or experimental results were edited.
