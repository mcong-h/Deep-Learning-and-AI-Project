import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/perception"))
from runtime_utils import fp32_arguments
from calibration_parity import check_precision, capture_predictor_settings


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.fields = dict(imgsz=640, batch=1, device="0", conf=.001, iou=.7, max_det=1000,
                           rect=True, augment=False, agnostic_nms=False, classes=None)
        self.observed = dict(input_dtypes=["torch.float32"], input_devices=["cuda:0"],
                             parameter_dtypes=["torch.float32"], parameter_devices=["cuda:0"],
                             autocast_enabled=[False], images_verified=32)

    def test_current_and_legacy_precision(self):
        for config, request in [({"quantize": 16, "half": True}, {"quantize": None}),
                                ({"half": True}, {"half": False})]:
            with self.subTest(config=config):
                self.assertEqual(fp32_arguments(config), request)
                args = SimpleNamespace(**self.fields, **request)
                self.assertEqual(capture_predictor_settings(args), vars(args))
                check_precision(vars(args), False, "cuda:0", self.observed, 32)
        with self.assertRaises(ValueError):
            fp32_arguments({})

    def test_unknown_conflicting_and_lower_precision_refused(self):
        for precision in [{}, {"half": None}, {"quantize": 16}, {"quantize": 8},
                          {"quantize": None, "half": True}]:
            with self.subTest(precision=precision), self.assertRaises(ValueError):
                check_precision(self.fields | precision, False, "cuda:0", self.observed, 32)

    def test_unknown_or_mixed_runtime_precision_refused(self):
        for key, val in [("input_dtypes", ["torch.float16"]), ("parameter_dtypes", []),
                         ("parameter_devices", ["cpu"]), ("parameter_dtypes", ["torch.float32", "torch.bfloat16"]),
                         ("input_devices", ["cuda:1"]), ("autocast_enabled", [True]), ("images_verified", 31)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_precision(self.fields | {"quantize": 32}, False, "cuda:0", self.observed | {key: val}, 32)
        for flag in (True, None):
            with self.assertRaises(ValueError):
                check_precision(self.fields | {"half": False}, flag, "cuda:0", self.observed, 32)

    def test_all_predictor_settings_must_exist(self):
        args = self.fields | {"quantize": None}
        del args["rect"]
        with self.assertRaisesRegex(ValueError, "rect"):
            capture_predictor_settings(SimpleNamespace(**args))

    def test_probe_attaches_to_native_module_and_observes_each_image(self):
        import torch
        from calibration_parity import ForwardPrecision
        net = torch.nn.Linear(1, 1)
        predictor = SimpleNamespace(model=SimpleNamespace(model=net))
        probe = ForwardPrecision()
        probe.attach(predictor)
        with self.assertRaisesRegex(ValueError, "No native"):
            probe.finish_image(0)
        net(torch.ones(1, 1))
        probe.finish_image(0)
        self.assertEqual(probe.evidence(), self.observed |
                         dict(input_devices=["cpu"], parameter_devices=["cpu"], images_verified=1))
        probe.detach()
        net(torch.ones(1, 1))
        self.assertEqual(probe.calls, 1)

    def test_release_requires_acceptance_and_original_bundle(self):
        import tempfile
        from unittest.mock import patch
        from calibration_parity import release_existing
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            fake = path / "bundle.json"
            fake.write_text("{}")
            for decision, error in [("cuda_reexport_required", "Material"), ("cpu_accepted", "SHA-256")]:
                with patch("calibration_parity.validate_evidence", return_value={"decision": decision}):
                    with self.assertRaisesRegex(ValueError, error):
                        release_existing(fake, path/"parity.json", path/"frozen")
                    self.assertFalse((path/"frozen").exists())
