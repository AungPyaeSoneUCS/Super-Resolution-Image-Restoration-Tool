from __future__ import annotations

import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import urlopen

from PIL import Image

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "tests" / "browser_download_app.py"


def _sample_png() -> bytes:
    payload = io.BytesIO()
    Image.new("RGB", (8, 8), (30, 60, 90)).save(payload, format="PNG")
    return payload.getvalue()


@unittest.skipIf(sync_playwright is None, "Install requirements-browser-test.txt to run browser tests")
class BrowserDownloadTests(unittest.TestCase):
    def test_download_saves_the_restored_png_in_a_browser(self) -> None:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]

        server_url = f"http://127.0.0.1:{port}"
        environment = os.environ.copy()
        environment["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(APP_PATH),
                "--server.headless=true",
                "--server.address=127.0.0.1",
                f"--server.port={port}",
                "--server.fileWatcherType=none",
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )

        try:
            self._wait_for_server(server, server_url)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                try:
                    page = browser.new_page(accept_downloads=True)
                    page.goto(server_url, wait_until="domcontentloaded")
                    page.locator("input[type='file']").first.set_input_files(
                        {
                            "name": "sample.png",
                            "mimeType": "image/png",
                            "buffer": _sample_png(),
                        }
                    )
                    page.get_by_text("sample.png", exact=True).wait_for()
                    page.get_by_role("button", name="Restore image", exact=True).click()
                    download_button = page.get_by_role(
                        "button", name="Download restored image (PNG)", exact=True
                    )
                    download_button.wait_for(timeout=60_000)

                    with page.expect_download() as download_event:
                        download_button.click()
                    download = download_event.value

                    self.assertEqual(download.suggested_filename, "ldm_sr_restored.png")
                    with tempfile.TemporaryDirectory() as output_directory:
                        output_path = Path(output_directory) / download.suggested_filename
                        download.save_as(output_path)
                        with Image.open(output_path) as restored:
                            restored.load()
                            self.assertEqual(restored.format, "PNG")
                            self.assertEqual(restored.size, (32, 32))
                            self.assertEqual(restored.getpixel((0, 0)), (30, 60, 90))
                finally:
                    browser.close()
        finally:
            if server.poll() is None:
                server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)

    def _wait_for_server(self, server: subprocess.Popen[bytes], server_url: str) -> None:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if server.poll() is not None:
                self.fail(f"Streamlit exited before becoming ready (exit code {server.returncode})")
            try:
                with urlopen(f"{server_url}/_stcore/health", timeout=1) as response:
                    if response.read() == b"ok":
                        return
            except OSError:
                time.sleep(0.25)
        self.fail("Streamlit did not become ready within 60 seconds")


if __name__ == "__main__":
    unittest.main()