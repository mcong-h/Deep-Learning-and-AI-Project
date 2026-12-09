"""UI state tests. Synthetic fixtures stay in tests and are never demo assets."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest
from test_adapter import metadata, observation, photo_bytes


class AppTests(unittest.TestCase):
    def app(self):
        app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        return app

    def seeded_app(self):
        app = self.app()
        app.radio(key="source_mode").set_value("Recorded inference").run()
        app.session_state["items"] = [{"filename": "UNIT-TEST-ONLY.png", "data": photo_bytes(), "metadata": metadata()}]
        app.session_state["observations"] = [observation()]
        app.run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_no_model_no_predictions_or_plan_buttons(self):
        app = self.app()
        buttons = {b.label: b.disabled for b in app.button}
        self.assertTrue(buttons["Analyze Care Labels"])
        self.assertTrue(buttons["Generate Laundry Plan"])
        self.assertTrue(any("not ready" in w.value for w in app.warning))
        self.assertNotIn("observations", app.session_state)

    def test_invalid_asset_paths_give_readable_error(self):
        app = self.app()
        app.text_input[0].set_value("/missing/best.pt")
        app.text_input[1].set_value("/missing/verified_release")
        app.run()
        next(b for b in app.button if b.label == "Verify artifacts & load model").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Missing official artifacts" in e.value for e in app.error))
        self.assertNotIn("engine", app.session_state)

    def test_generate_plan_changes_step_and_displays_actual_solver_output(self):
        app = self.seeded_app()
        next(b for b in app.button if b.label == "Generate Laundry Plan").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["step"], "3 · Plan")
        self.assertEqual(app.session_state["plan_result"][0].loads[0].program.temp, 30)
        self.assertEqual([m.value for m in app.metric][:3], ["1", "1", "0"])

    def test_metadata_change_invalidates_old_plan_not_image_evidence(self):
        app = self.seeded_app()
        next(b for b in app.button if b.label == "Generate Laundry Plan").click().run()
        app.session_state["next_step"] = "1 · Garments"
        app.run()
        next(s for s in app.selectbox if s.label == "Material").set_value("silk").run()
        self.assertEqual(len(app.exception), 0)
        self.assertNotIn("plan_result", app.session_state)
        self.assertIn("observations", app.session_state)
        self.assertEqual(app.session_state["items"][0]["metadata"]["material"], "silk")

    def test_mode_switch_clears_recorded_observations_and_basket(self):
        app = self.seeded_app()
        app.radio(key="source_mode").set_value("Live photos").run()
        self.assertEqual(len(app.exception), 0)
        self.assertNotIn("observations", app.session_state)
        self.assertEqual(app.session_state["items"], [])

    def test_evidence_view_works_without_a_detector(self):
        app = self.seeded_app()
        app.session_state["next_step"] = "2 · Evidence"
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.dataframe), 1)
        self.assertEqual(len(app.dataframe[0].value), 5)

    def test_multiple_uploads_preview_and_manual_metadata(self):
        app = self.app()
        app.file_uploader[0].set_value([(f"label-{i}.png", photo_bytes(), "image/png") for i in range(4)]).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.session_state["items"]), 4)
        self.assertEqual(len(app.selectbox), 12)
        next(s for s in app.selectbox if s.label == "Material").set_value("silk").run()
        self.assertEqual(app.session_state["items"][0]["metadata"]["material"], "silk")
        self.assertNotIn("observations", app.session_state)

    def test_photo_replacement_and_removal_clear_analysis_and_plan(self):
        app = self.app()
        app.file_uploader[0].set_value([("first.png", photo_bytes(), "image/png")]).run()
        app.session_state["observations"] = [observation()]
        app.session_state["plan_result"] = "stale sentinel"
        app.file_uploader[0].set_value([("replacement.png", photo_bytes(), "image/png")]).run()
        self.assertEqual(len(app.exception), 0)
        self.assertNotIn("observations", app.session_state)
        self.assertNotIn("plan_result", app.session_state)
        self.assertEqual(app.session_state["items"][0]["filename"], "replacement.png")
        app.file_uploader[0].clear().run()
        self.assertEqual(app.session_state["items"], [])

    def test_too_many_or_corrupt_photos_block_analysis(self):
        app = self.app()
        app.file_uploader[0].set_value([(f"label-{i}.png", photo_bytes(), "image/png") for i in range(7)]).run()
        self.assertTrue(any("at most six" in e.value for e in app.error))
        self.assertEqual(app.session_state["items"], [])
        app.file_uploader[0].set_value([("broken.png", b"bad photo", "image/png")]).run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("could not be decoded" in e.value for e in app.error))

    def test_invalid_replay_cannot_enable_planning(self):
        app = self.app()
        app.radio(key="source_mode").set_value("Recorded inference").run()
        app.file_uploader[0].set_value(("invalid.json", b"{}", "application/json")).run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Invalid recording" in e.value for e in app.error))
        self.assertTrue(next(b for b in app.button if b.label == "Generate Laundry Plan").disabled)


if __name__ == "__main__":
    unittest.main()
