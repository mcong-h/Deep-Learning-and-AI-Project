"""Connect uploaded photos to the existing detector, calibration and exact planner.

No fitting, annotation lookup, oracle decisions or research-output writes occur here.
The existing batch export commands require frozen evaluation data, so this module
reuses their prediction primitives without invoking their evaluation entry points.
"""
from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import io
import json
from itertools import combinations
import math
import os
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "code", ROOT / "code/perception"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from calibration_apply import require_ready
from calibration_models import predict
from calibration_parity import validate_evidence
from dataset_utils import Box, sha256_file
from detection_analysis import symbol_scores
from heldout_calibration import MODEL_SHA256, RELEASE_SHA256
from predict_detector import BASELINE_CHECKPOINT_SHA256, BASELINE_SETTINGS, initialize_inference
from runtime_utils import load_checkpoint, fp32_arguments, reject_incomplete_nms
from validation_diagnostics import official_classes
from planning.garment_planner import (
    CARE_CLASSES, CAPACITY, DELICATES, Garment, Plan, _eligible, _exposures,
    plan_basket, preference_cost, program_cost,
)
from planning.paper_reproduction import MATERIALS, material_compatible

CONFIG_PATH = ROOT / "results/final_design/planner_config.json"
CONFIG_SHA256 = "348667d06a3c586ba713748d33a690d9a70bfdd10911a781fb743c6030493d12"
MAX_GARMENTS = 6
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_RECORDING_BYTES = 110 * 1024 * 1024
LABELS = {"30C": "Wash at 30°C or below", "40C": "Wash at 40°C or below",
          "DN_bleach": "Do not bleach", "DN_wash": "Do not wash", "hand_wash": "Hand wash"}
METHODS = {"30C": "Logistic calibration", "40C": "Logistic calibration",
           "DN_bleach": "Validation prevalence (constant)",
           "DN_wash": "Raw score, unchanged", "hand_wash": "Raw score, unchanged"}
REASONS = {
    "no_wash_evidence": "No planning-relevant symbol was retained. Read the label manually or take a clearer photo.",
    "risk_exceeds_tolerance": "Every candidate machine program exceeds the frozen restriction-score tolerance (0.10). Review the care label before washing.",
}


class DemoError(ValueError):
    """A user-actionable input or artifact problem."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_config() -> dict:
    if sha256_file(CONFIG_PATH) != CONFIG_SHA256:
        raise DemoError("Frozen planner configuration has changed; restore the repository's released file.")
    return json.loads(CONFIG_PATH.read_text())


def decode_photo(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise DemoError("Each photo must be nonempty and at most 12 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as photo:
                if photo.format not in {"JPEG", "PNG", "WEBP"}:
                    raise DemoError("Use JPEG, PNG or WebP. Export HEIC photos as JPEG first.")
                if photo.width * photo.height > MAX_PIXELS:
                    raise DemoError("Photo exceeds 24 megapixels; resize it before uploading.")
                if getattr(photo, "n_frames", 1) != 1:
                    raise DemoError("Use a single still photo, not an animated image.")
                photo.verify()
            with Image.open(io.BytesIO(data)) as photo:
                return ImageOps.exif_transpose(photo).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise DemoError("This photo could not be decoded. Export a fresh JPEG or PNG.") from exc


@dataclass(frozen=True)
class Assets:
    checkpoint: Path
    release: Path  # extracted verified_release directory

    @property
    def models(self):
        return self.release / "frozen_calibration/fitted_calibrators.json"

    @property
    def release_record(self):
        return self.release / "frozen_calibration/calibration_release.json"

    @property
    def parity(self):
        return self.release / "parity/parity_result.json"

    def missing(self) -> list[str]:
        required = [self.checkpoint, self.models, self.release_record, self.parity,
                    self.parity.with_name("box_differences.csv"),
                    self.parity.with_name("image_class_differences.csv")]
        return [str(p) for p in required if not p.is_file()]


def validate_bundle_bytes(data: bytes) -> dict:
    if digest(data) != MODEL_SHA256:
        raise DemoError("Calibration parameters do not match the released fitted_calibrators.json SHA-256.")
    bundle = json.loads(data)
    require_ready(bundle)
    expected = {"30C": "logistic", "40C": "logistic", "DN_bleach": "prevalence",
                "DN_wash": "raw", "hand_wash": "raw"}
    if {k: v["method"] for k, v in bundle["classes"].items()} != expected:
        raise DemoError("Unexpected released calibration methods.")
    return bundle


def validate_assets(assets: Assets) -> tuple[dict, bytes]:
    missing = assets.missing()
    if missing:
        raise DemoError("Missing official artifacts:\n" + "\n".join(missing))
    if sha256_file(assets.checkpoint) != BASELINE_CHECKPOINT_SHA256:
        raise DemoError("Checkpoint hash does not match the official YOLOv8n best.pt. Generic YOLO and ResNet weights are not supported.")
    data = assets.models.read_bytes()
    bundle = validate_bundle_bytes(data)
    if sha256_file(assets.release_record) != RELEASE_SHA256:
        raise DemoError("Calibration release record differs from the published release.")
    evidence = validate_evidence(assets.parity)
    record = json.loads(assets.release_record.read_text())
    parity_hash = sha256_file(assets.parity)
    if (evidence["decision"] != "cpu_accepted" or record["refit"] is not False
            or record["parity_result_sha256"] != parity_hash
            or bundle["input_sha256"]["parity_result"] != parity_hash
            or record["released_fitted_calibrators_sha256"] != MODEL_SHA256):
        raise DemoError("Calibration and parity evidence do not belong to the same frozen release.")
    load_config()
    return bundle, data


def validate_scores(scores: dict) -> dict[str, float]:
    if not isinstance(scores, dict) or set(scores) != set(CARE_CLASSES):
        raise DemoError("All five planning scores are required.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise DemoError("Scores must be finite numbers between zero and one.")
    return {k: float(scores[k]) for k in CARE_CLASSES}


def calibrate(raw: dict, bundle: dict) -> dict[str, float]:
    raw = validate_scores(raw)
    selected = {}
    for name in CARE_CLASSES:
        scores = np.array([raw[name]], dtype=float)
        selected[name] = float(predict(bundle["classes"][name], scores, scores > 0)[0])
    return validate_scores(selected)


def scores_from_detections(detections: list[dict], names: list[str]) -> dict:
    if not isinstance(detections, list) or len(detections) >= BASELINE_SETTINGS["max_det"]:
        raise DemoError("Detection output reached its limit or is malformed; no plan was generated.")
    predictions = []
    for d in detections:
        cid, confidence, coords = d["class_id"], d["confidence"], d["xywhn"]
        if (type(cid) is not int or not 0 <= cid < len(names)
                or isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence) or not BASELINE_SETTINGS["conf"] <= confidence <= 1
                or len(coords) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or not 0 <= v <= 1 for v in coords)
                or coords[2] <= 0 or coords[3] <= 0):
            raise DemoError("Invalid detector box, class or score.")
        predictions.append({"box": Box(cid, *coords), "confidence": confidence})
    all_scores = symbol_scores(predictions, len(names))
    return validate_scores({k: all_scores[names.index(k)] for k in CARE_CLASSES})


def runtime_versions() -> dict:
    out = {}
    for name in ("ultralytics", "torch", "torchvision", "numpy", "Pillow", "streamlit"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def source_fingerprint() -> str:
    paths = ["demo/adapter.py", "code/planning/garment_planner.py", "code/planning/paper_reproduction.py",
             "code/perception/calibration_models.py", "code/perception/runtime_utils.py",
             "code/perception/detection_analysis.py"]
    return digest("".join(sha256_file(ROOT / p) for p in paths).encode())


class InferenceEngine:
    """Session-owned CPU model; no global cache of user photographs or predictions."""
    def __init__(self, assets: Assets):
        self.bundle, self.bundle_bytes = validate_assets(assets)
        if runtime_versions()["ultralytics"] != "8.4.216":
            raise DemoError("Install demo/requirements-inference.txt; inference requires ultralytics==8.4.216.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "demo/.runtime/ultralytics"))
        os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "demo/.runtime/matplotlib"))
        self.names = official_classes()
        self.model = load_checkpoint(assets.checkpoint, self.names)
        initialize_inference(BASELINE_SETTINGS["seed"])
        self.provenance = {
            "checkpoint_sha256": BASELINE_CHECKPOINT_SHA256,
            "calibration_sha256": MODEL_SHA256, "config_sha256": CONFIG_SHA256,
            "source_sha256": source_fingerprint(), "versions": runtime_versions(),
            "settings": dict(BASELINE_SETTINGS), "device": "cpu", "precision": "fp32",
        }

    def analyze(self, photos: list[tuple[str, bytes]]) -> list[dict]:
        if not 1 <= len(photos) <= MAX_GARMENTS or len({i for i, _ in photos}) != len(photos):
            raise DemoError("Upload 1–6 garments with unique identifiers.")
        decoded = [(gid, data, decode_photo(data)) for gid, data in photos]
        observations = []
        # One image at a time matches the official batch=1 validation export.
        for gid, data, photo in decoded:
            with reject_incomplete_nms():
                results = list(self.model.predict(
                    source=[photo], stream=True, imgsz=640, batch=1, device="cpu",
                    conf=.001, iou=.7, max_det=1000, agnostic_nms=False, augment=False,
                    **fp32_arguments(), save=False, verbose=False))
            if len(results) != 1:
                raise DemoError("Incomplete inference output; retry the photo.")
            detections = []
            boxes = results[0].boxes
            if boxes is not None:
                for cls, conf, xywh in zip(boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist(),
                                          boxes.xywhn.cpu().tolist(), strict=True):
                    detections.append(dict(class_id=int(cls), confidence=float(conf), xywhn=list(xywh)))
            raw = scores_from_detections(detections, self.names)
            observations.append({"garment_id": gid, "image_sha256": digest(data),
                                 "raw": raw, "calibrated": calibrate(raw, self.bundle),
                                 "detections": detections})
        return observations


def make_garment(metadata: dict, observation: dict) -> Garment:
    gid = metadata.get("garment_id")
    if not isinstance(gid, str) or not gid.strip() or len(gid) > 80 or gid != observation.get("garment_id"):
        raise DemoError("Garment identifiers are missing or do not match their photos.")
    if type(metadata.get("prefer_bleach")) is not bool or type(metadata.get("preferred_temp")) is not int:
        raise DemoError("Use a supported temperature and a yes/no bleach preference.")
    try:
        return Garment(gid, metadata["material"], metadata["color"], metadata["preferred_temp"],
                       metadata["prefer_bleach"], validate_scores(observation["raw"]),
                       validate_scores(observation["calibrated"]), truth=frozenset())
    except (KeyError, ValueError) as exc:
        raise DemoError(f"Invalid garment metadata or care scores: {exc}") from exc


def generate_plan(metadata: list[dict], observations: list[dict], method="calibrated") -> tuple[Plan, list[Garment]]:
    if method not in {"raw", "calibrated"}:
        raise DemoError("This upload demo supports raw and calibrated policies only; no oracle is available.")
    if not 1 <= len(metadata) <= MAX_GARMENTS or len(metadata) != len(observations):
        raise DemoError("Each of 1–6 garments must have one completed photo analysis.")
    lookup = {o["garment_id"]: o for o in observations}
    ids = [m["garment_id"] for m in metadata]
    if len(lookup) != len(observations) or len(set(ids)) != len(ids) or set(ids) != set(lookup):
        raise DemoError("Photo analysis and garment identifiers differ. Analyze the current basket again.")
    garments = [make_garment(m, lookup[m["garment_id"]]) for m in metadata]
    config = load_config()
    plan = plan_basket(garments, method, config)
    assigned = [gid for load in plan.loads for gid in load.garment_ids] + list(plan.deferred)
    if Counter(assigned) != Counter(ids):
        raise DemoError("Planner did not assign or defer each garment exactly once.")
    return plan, garments


def describe_load(load, garments: list[Garment], method: str) -> dict:
    lookup = {g.garment_id: g for g in garments}
    members = [lookup[gid] for gid in load.garment_ids]
    config = load_config()
    if (not 1 <= len(members) <= CAPACITY or len({g.color for g in members}) != 1
            or any(not material_compatible(a.material, b.material) for a, b in combinations(members, 2))
            or any(load.program not in _eligible(g, method, config, config["main_tolerance"])[0] for g in members)):
        raise DemoError("Load explanation failed its constraint checks.")
    contributions = []
    for g in members:
        scores = g.raw if method == "raw" else g.calibrated
        terms = {name: scores[name] for name in _exposures(load.program)}
        contributions.append({"garment": g.garment_id, "restriction_score_sum": min(1., math.fsum(terms.values())),
                              "terms": terms, "preference_shortfall": preference_cost(g, load.program)})
    return {
        "text": f"Same {members[0].color} color group; all material pairs are compatible in the paper's model. "
                f"{len(members)} of {CAPACITY} slots. Every garment admits this common program at the frozen 0.10 tolerance.",
        "operating_cost": program_cost(load.program), "members": contributions,
    }


def evidence_notes(observation: dict, material: str | None = None) -> list[str]:
    raw = observation["raw"]
    notes = []
    if not any(raw.values()):
        notes.append("No planning-relevant detection: manual review is required, even if calibration returns nonzero scores.")
    elif raw["30C"] == raw["40C"] == 0:
        notes.append("Neither temperature symbol was retained: the planner considers only 30°C without bleach.")
    if raw["DN_bleach"] == 0:
        notes.append("Do-not-bleach was not detected: the missing-evidence guard disables bleach.")
    if material in DELICATES:
        notes.append("The study's material rule restricts this fabric category to 30°C without bleach.")
    return notes


def export_recording(items: list[dict], observations: list[dict], engine: InferenceEngine) -> bytes:
    """Only called after real inference; contains original photos, never labels."""
    generate_plan([i["metadata"] for i in items], observations)
    by_id = {o["garment_id"]: o for o in observations}
    for item in items:
        if digest(item["data"]) != by_id[item["metadata"]["garment_id"]]["image_sha256"]:
            raise DemoError("The photo has changed since analysis; analyze it again before recording.")
    return json.dumps({
        "schema_version": 1, "kind": "recorded_model_inference",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": engine.provenance,
        "calibration_file_base64": base64.b64encode(engine.bundle_bytes).decode(),
        "items": [{"filename": i["filename"], "metadata": i["metadata"],
                   "image_base64": base64.b64encode(i["data"]).decode(),
                   "observation": by_id[i["metadata"]["garment_id"]]} for i in items],
    }, indent=2, allow_nan=False).encode()


def import_recording(data: bytes) -> tuple[list[dict], list[dict], dict]:
    """Validate photo/box/score links and recompute released calibration on replay.

    Local recordings are integrity-checked, not cryptographically authenticated.
    Replaying never runs the detector and the UI must always say so.
    """
    try:
        if not data or len(data) > MAX_RECORDING_BYTES:
            raise DemoError("Recording must be nonempty and at most 110 MB.")
        record = json.loads(data)
        if record["schema_version"] != 1 or record["kind"] != "recorded_model_inference":
            raise DemoError("Use a recording downloaded from this demo after real analysis.")
        provenance = record["provenance"]
        expected = {"checkpoint_sha256": BASELINE_CHECKPOINT_SHA256, "calibration_sha256": MODEL_SHA256,
                    "config_sha256": CONFIG_SHA256, "source_sha256": source_fingerprint(),
                    "settings": BASELINE_SETTINGS, "device": "cpu", "precision": "fp32"}
        if any(provenance.get(k) != v for k, v in expected.items()):
            raise DemoError("Recording uses a different model, configuration or adapter version. Re-record with this version.")
        bundle = validate_bundle_bytes(base64.b64decode(record["calibration_file_base64"], validate=True))
        if not 1 <= len(record["items"]) <= MAX_GARMENTS:
            raise DemoError("Recording must contain 1–6 garments.")
        names = official_classes()
        items, observations = [], []
        for entry in record["items"]:
            photo = base64.b64decode(entry["image_base64"], validate=True)
            decode_photo(photo)
            observation = entry["observation"]
            if digest(photo) != observation["image_sha256"]:
                raise DemoError("A recorded photo does not match its analysis.")
            raw = scores_from_detections(observation["detections"], names)
            selected = calibrate(raw, bundle)
            if raw != validate_scores(observation["raw"]) or any(
                not math.isclose(selected[k], validate_scores(observation["calibrated"])[k], rel_tol=1e-12, abs_tol=1e-12)
                for k in CARE_CLASSES
            ):
                raise DemoError("Recorded scores do not match recorded detections and released calibration.")
            items.append({"filename": Path(entry["filename"]).name, "data": photo, "metadata": entry["metadata"]})
            observations.append(observation)
        generate_plan([i["metadata"] for i in items], observations)
        return items, observations, record
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, DemoError):
            raise
        raise DemoError(f"Invalid recording: {exc}") from exc
