from __future__ import annotations

import io
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class _FakeModel:
    device = "cpu"

    def __init__(self) -> None:
        self.last_num_inference_steps: int | None = None

    def restore(self, image: Image.Image, **kwargs: object) -> list[Image.Image]:
        self.last_num_inference_steps = kwargs.get("num_inference_steps")
        return [image.resize((image.width * 4, image.height * 4))]


def _sample_png() -> bytes:
    payload = io.BytesIO()
    Image.new("RGB", (8, 8), (30, 60, 90)).save(payload, format="PNG")
    return payload.getvalue()


def _run_with_sample_upload() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    app.file_uploader(key="input_False").upload("sample.png", _sample_png()).run()
    return app


class ImageRestorationUiTests(unittest.TestCase):
    def test_upload_shows_image_details_and_workflow_steps(self) -> None:
        app = _run_with_sample_upload()

        self.assertFalse(app.exception)
        self.assertIn("1. Add your image", [item.value for item in app.subheader])
        self.assertIn("Original image", [item.value for item in app.subheader])
        self.assertTrue(any(item.label == "File name" and item.value == "sample.png" for item in app.metric))
        self.assertTrue(any(item.label == "Model input dimensions" and item.value == "8 × 8 px" for item in app.metric))

    def test_restoration_shows_output_details_and_download(self) -> None:
        with patch("streamlit.badge") as badge:
            with patch("src.model.LDMSRModel.from_config", return_value=_FakeModel()):
                app = _run_with_sample_upload()
                app.button(key="restore_image").click().run()

        self.assertFalse(app.exception)
        self.assertIn("Restored output", [item.value for item in app.subheader])
        self.assertTrue(any(item.label == "Output file name" and item.value == "ldm_sr_restored.png" for item in app.metric))
        self.assertTrue(any(item.label == "Output dimensions" and item.value == "32 × 32 px" for item in app.metric))
        self.assertTrue(any(item.label == "Output format" and item.value == "PNG" for item in app.metric))
        self.assertTrue(app.get("download_button"))
        rendered_badges = [call.args[0] for call in badge.call_args_list]
        self.assertIn("Step 1 of 3 · Complete", rendered_badges)
        self.assertIn("Step 2 of 3 · Complete", rendered_badges)
        self.assertIn("Step 3 of 3 · Complete", rendered_badges)

    def test_model_loading_error_is_shown_as_a_failed_step(self) -> None:
        st.cache_resource.clear()
        try:
            with patch("streamlit.badge") as badge:
                with patch(
                    "src.model.LDMSRModel.from_config",
                    side_effect=RuntimeError("weights unavailable"),
                ):
                    app = _run_with_sample_upload()
                    app.button(key="restore_image").click().run()
        finally:
            st.cache_resource.clear()

        self.assertFalse(app.exception)
        self.assertTrue(any("Step 2 of 3 failed: weights unavailable" in item.value for item in app.error))
        self.assertIn("Step 2 of 3 · Error", [call.args[0] for call in badge.call_args_list])

    def test_download_uses_valid_png_without_rerunning(self) -> None:
        with patch("streamlit.download_button") as download_button:
            with patch("src.model.LDMSRModel.from_config", return_value=_FakeModel()):
                app = _run_with_sample_upload()
                app.button(key="restore_image").click().run()

        self.assertFalse(app.exception)
        download_button.assert_called_once()
        download_options = download_button.call_args.kwargs
        self.assertEqual(download_options.get("on_click"), "ignore")
        self.assertEqual(download_options["file_name"], "ldm_sr_restored.png")
        self.assertEqual(download_options["mime"], "image/png")

        with Image.open(io.BytesIO(download_options["data"])) as downloaded:
            downloaded.load()
            self.assertEqual(downloaded.format, "PNG")
            self.assertEqual(downloaded.size, (32, 32))
            self.assertEqual(downloaded.getpixel((0, 0)), (30, 60, 90))

    def test_custom_ddim_steps_are_passed_to_the_model(self) -> None:
        model = _FakeModel()
        st.cache_resource.clear()
        try:
            with patch("src.model.LDMSRModel.from_config", return_value=model):
                app = _run_with_sample_upload()
                app.segmented_control(key="ddim_steps_choice").set_value("Custom").run()
                app.number_input(key="custom_ddim_steps").set_value(73).run()
                app.button(key="restore_image").click().run()
        finally:
            st.cache_resource.clear()

        self.assertFalse(app.exception)
        self.assertEqual(model.last_num_inference_steps, 73)