"""Synthetic unit fixtures test integration rules, never demonstration predictions."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image
from demo import adapter as a


def photo_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(stream, format="PNG")
    return stream.getvalue()


def observation(gid="Garment 1", **overrides):
    raw = dict.fromkeys(a.CARE_CLASSES, 0.) | {"30C": .8, "DN_bleach": .8}
    raw.update(overrides)
    return {"garment_id": gid, "image_sha256": a.digest(photo_bytes()), "raw": raw,
            "calibrated": dict(raw), "detections": []}


def metadata(gid="Garment 1", **overrides):
    return {"garment_id": gid, "material": "cotton", "color": "dark", "preferred_temp": 30,
            "prefer_bleach": False} | overrides


class UploadTests(unittest.TestCase):
    def test_photo_and_exif_orientation(self):
        self.assertEqual(a.decode_photo(photo_bytes()).size, (64, 48))
        stream = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (20, 40)).save(stream, format="JPEG", exif=exif)
        self.assertEqual(a.decode_photo(stream.getvalue()).size, (40, 20))

    def test_invalid_size_format_and_corruption(self):
        for data in (b"", b"not an image", b"x"*(a.MAX_IMAGE_BYTES+1)):
            with self.subTest(length=len(data)), self.assertRaises(a.DemoError):
                a.decode_photo(data)
        stream = io.BytesIO()
        Image.new("RGB", (16, 16)).save(stream, format="GIF")
        with self.assertRaisesRegex(a.DemoError, "JPEG"):
            a.decode_photo(stream.getvalue())
        with patch.object(a, "MAX_PIXELS", 100), self.assertRaisesRegex(a.DemoError, "megapixels"):
            a.decode_photo(photo_bytes())


class ScoreTests(unittest.TestCase):
    def test_max_confidence_per_class_not_one_garment_per_box(self):
        names = a.official_classes()
        cid = names.index("30C")
        boxes = [{"class_id": cid, "confidence": v, "xywhn": [.5, .5, .2, .2]} for v in [.2, .8]]
        raw = a.scores_from_detections(boxes, names)
        self.assertEqual(raw["30C"], .8)
        self.assertEqual(sum(v > 0 for v in raw.values()), 1)
        plan, _ = a.generate_plan([metadata()], [observation(**raw)])
        self.assertEqual(sum(len(x.garment_ids) for x in plan.loads), 1)

    def test_empty_detections_are_zero_scores(self):
        self.assertEqual(a.scores_from_detections([], a.official_classes()), dict.fromkeys(a.CARE_CLASSES, 0.))

    def test_invalid_or_truncated_detector_output_rejected(self):
        names = a.official_classes()
        good = {"class_id": 0, "confidence": .9, "xywhn": [.5, .5, .2, .2]}
        for bad in [good | {"class_id": 49}, good | {"confidence": float("nan")},
                    good | {"confidence": .00001}, good | {"xywhn": [0, 0, -1, 0]}]:
            with self.subTest(bad=bad), self.assertRaises(a.DemoError):
                a.scores_from_detections([bad], names)
        with self.assertRaises(a.DemoError):
            a.scores_from_detections([good]*1000, names)

    def test_invalid_scores_rejected(self):
        for bad in [float("nan"), float("inf"), -.1, 1.1, True, "0.5"]:
            with self.subTest(bad=bad), self.assertRaises(a.DemoError):
                a.validate_scores(observation()["raw"] | {"30C": bad})
        with self.assertRaises(a.DemoError):
            a.validate_scores({"30C": .5})

    def test_calibration_calls_existing_predict_including_missing_indicator(self):
        # Parameters here are deliberately synthetic and cannot pass artifact validation.
        bundle = {"classes": {k: {"method": "raw"} for k in a.CARE_CLASSES}}
        bundle["classes"]["30C"] = {"method": "logistic", "center": 0., "scale": 1., "coefficients": [0., 0., 1.]}
        bundle["classes"]["DN_bleach"] = {"method": "prevalence", "probability": .8}
        raw = observation(**{"30C": 0., "DN_wash": .04})["raw"]
        with patch.object(a, "predict", wraps=a.predict) as predictor:
            result = a.calibrate(raw, bundle)
        self.assertEqual(predictor.call_count, 5)
        self.assertAlmostEqual(result["30C"], .7310585786300049)
        self.assertEqual(result["DN_bleach"], .8)
        self.assertEqual(result["DN_wash"], raw["DN_wash"])
        with self.assertRaisesRegex(a.DemoError, "SHA-256"):
            a.validate_bundle_bytes(json.dumps(bundle).encode())


class PlanningIntegrationTests(unittest.TestCase):
    def test_frozen_configuration_and_actual_solver_are_used(self):
        self.assertEqual(a.load_config()["main_tolerance"], .1)
        with patch.object(a, "plan_basket", wraps=a.plan_basket) as solver:
            plan, garments = a.generate_plan([metadata()], [observation()])
        self.assertEqual(solver.call_count, 1)
        self.assertEqual(solver.call_args.args[2], a.load_config())
        self.assertEqual(garments[0].truth, frozenset())
        self.assertEqual(plan.loads[0].program.temp, 30)

    def test_material_color_and_preferences_validation(self):
        for changes in [{"material": "denim"}, {"color": "red"}, {"preferred_temp": 60},
                        {"preferred_temp": True}, {"prefer_bleach": "yes"}, {"prefer_bleach": True}]:
            with self.subTest(changes=changes), self.assertRaises(a.DemoError):
                a.make_garment(metadata(**changes), observation())

    def test_missing_duplicate_and_foreign_identifiers(self):
        for metas, observations in [([], []), ([metadata()], []),
            ([metadata(), metadata()], [observation(), observation()]),
            ([metadata()], [observation("foreign")]),
            ([metadata(str(i)) for i in range(7)], [observation(str(i)) for i in range(7)])]:
            with self.subTest(count=len(metas)), self.assertRaises(a.DemoError):
                a.generate_plan(metas, observations)

    def test_no_oracle_or_ground_truth_in_upload_workflow(self):
        obs = observation() | {"truth": ["DN_wash", "hand_wash"]}
        self.assertEqual(a.generate_plan([metadata()], [obs])[0], a.generate_plan([metadata()], [observation()])[0])
        for method in ["oracle", "prevalence", "hard"]:
            with self.assertRaises(a.DemoError):
                a.generate_plan([metadata()], [obs], method)

    def test_no_evidence_defers_despite_nonzero_calibration(self):
        obs = observation(**dict.fromkeys(a.CARE_CLASSES, 0.))
        obs["calibrated"] = dict.fromkeys(a.CARE_CLASSES, .5)
        plan, _ = a.generate_plan([metadata()], [obs])
        self.assertEqual(plan.deferred, {"Garment 1": "no_wash_evidence"})

    def test_exclusion_boundary_and_both_secondary_scores(self):
        for score, deferred in [(.1, False), (.100001, True)]:
            plan, _ = a.generate_plan([metadata()], [observation(DN_wash=score)])
            self.assertEqual(bool(plan.deferred), deferred)
        plan, _ = a.generate_plan([metadata()], [observation(DN_wash=.06, hand_wash=.05)])
        self.assertEqual(plan.deferred["Garment 1"], "risk_exceeds_tolerance")

    def test_missing_temperature_and_bleach_guards(self):
        obs = observation(**{"30C": 0., "40C": 0., "DN_bleach": .01})
        plan, _ = a.generate_plan([metadata(color="white", preferred_temp=50, prefer_bleach=True)], [obs])
        self.assertEqual(plan.loads[0].program.temp, 30)
        self.assertFalse(plan.loads[0].program.bleach)
        obs = observation(**{"30C": .001, "DN_bleach": 0.})
        plan, _ = a.generate_plan([metadata(color="white", prefer_bleach=True)], [obs], "raw")
        self.assertFalse(plan.loads[0].program.bleach)

    def test_material_color_and_exactly_once_constraints(self):
        metas = [metadata(str(i), **props) for i, props in enumerate([
            {}, {}, {"material": "silk"}, {"color": "white"}, {}, {}])]
        observations = [observation(str(i)) for i in range(6)]
        observations[-1] = observation("5", hand_wash=.9)
        plan, garments = a.generate_plan(metas, observations)
        self.assertEqual(plan.deferred, {"5": "risk_exceeds_tolerance"})
        all_ids = [i for load in plan.loads for i in load.garment_ids] + list(plan.deferred)
        self.assertCountEqual(all_ids, [str(i) for i in range(6)])
        self.assertEqual(len(all_ids), len(set(all_ids)))
        for load in plan.loads:
            explanation = a.describe_load(load, garments, "calibrated")
            self.assertTrue(all(m["restriction_score_sum"] <= .1 for m in explanation["members"]))
            self.assertLessEqual(len(load.garment_ids), 6)
        self.assertEqual(len(plan.loads), 3)

    def test_raw_and_calibrated_comparison_can_differ_or_match(self):
        obs = observation(**{"30C": .01, "40C": .01})
        obs["calibrated"]["30C"] = .8
        metas = [metadata(preferred_temp=50)]
        raw, _ = a.generate_plan(metas, [obs], "raw")
        calibrated, _ = a.generate_plan(metas, [obs], "calibrated")
        self.assertEqual(raw.loads[0].program.temp, 50)
        self.assertEqual(calibrated.loads[0].program.temp, 30)
        self.assertEqual(a.generate_plan([metadata()], [observation()], "raw")[0],
                         a.generate_plan([metadata()], [observation()], "calibrated")[0])

    def test_explanation_refuses_an_incompatible_load(self):
        plan, garments = a.generate_plan([metadata("a"), metadata("b")], [observation("a"), observation("b")])
        garments[1] = replace(garments[1], material="silk")
        with self.assertRaises(a.DemoError):
            a.describe_load(plan.loads[0], garments, "calibrated")


class ArtifactAndRecordingTests(unittest.TestCase):
    def test_missing_artifacts_do_not_load_any_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(a, "load_checkpoint") as loader:
            with self.assertRaisesRegex(a.DemoError, "Missing official artifacts"):
                a.InferenceEngine(a.Assets(Path(tmp)/"best.pt", Path(tmp)/"verified_release"))
            loader.assert_not_called()

    def test_wrong_checkpoint_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(a, "load_checkpoint") as loader:
            assets = a.Assets(Path(tmp)/"best.pt", Path(tmp)/"verified_release")
            for filename in assets.missing():
                p = Path(filename)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("not official")
            with self.assertRaisesRegex(a.DemoError, "Checkpoint hash"):
                a.InferenceEngine(assets)
            loader.assert_not_called()

    def test_invalid_recordings_are_not_accepted_as_real_inference(self):
        for data in [b"", b"not-json", b"{}", b'{"schema_version":1,"kind":"synthetic"}']:
            with self.subTest(data=data), self.assertRaises(a.DemoError):
                a.import_recording(data)

    def test_modified_frozen_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"config.json"
            path.write_text('{"main_tolerance":0.9}')
            with patch.object(a, "CONFIG_PATH", path), self.assertRaises(a.DemoError):
                a.load_config()


@unittest.skipUnless(os.getenv("LAUNDRY_CHECKPOINT") and os.getenv("LAUNDRY_RELEASE_DIR")
                     and os.getenv("LAUNDRY_TEST_IMAGES"), "Official artifacts and real test photos not provided")
class OfficialArtifactTests(unittest.TestCase):
    def test_real_inference_calibration_planning_and_replay(self):
        assets = a.Assets(Path(os.environ["LAUNDRY_CHECKPOINT"]), Path(os.environ["LAUNDRY_RELEASE_DIR"]))
        engine = a.InferenceEngine(assets)
        paths = [Path(p) for p in os.environ["LAUNDRY_TEST_IMAGES"].split(os.pathsep)]
        self.assertGreaterEqual(len(paths), 2, "Supply at least two real label photos for end-to-end verification")
        items = [{"filename": p.name, "data": p.read_bytes(), "metadata": metadata(f"Garment {i}")}
                 for i, p in enumerate(paths, 1)]
        observations = engine.analyze([(i["metadata"]["garment_id"], i["data"]) for i in items])
        plan, garments = a.generate_plan([i["metadata"] for i in items], observations)
        recording = a.export_recording(items, observations, engine)
        restored, replay_observations, _ = a.import_recording(recording)
        self.assertEqual(plan, a.generate_plan([i["metadata"] for i in restored], replay_observations)[0])
        self.assertTrue(all(not g.truth for g in garments))
        changed = json.loads(recording)
        changed["items"][0]["observation"]["image_sha256"] = "0"*64
        with self.assertRaises(a.DemoError):
            a.import_recording(json.dumps(changed).encode())


if __name__ == "__main__":
    unittest.main()
