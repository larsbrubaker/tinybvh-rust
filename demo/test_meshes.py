"""Exercise the Pages preset build without a network or sibling checkouts."""
from io import BytesIO
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import BadZipFile, ZipFile


def unavailable(code=503):
    return HTTPError("https://example.invalid", code, "unavailable", {}, None)


class Presets(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name) / "checkout" / "tinybvh-rust" / "demo"
        self.folder.mkdir(parents=True)
        self.script = self.folder / "meshes.py"
        self.script.write_bytes(Path(__file__).with_name("meshes.py").read_bytes())

    def run_build(self, responses):
        with patch("urllib.request.urlopen", side_effect=responses) as self.get, \
                patch("time.sleep") as self.sleep:
            runpy.run_path(str(self.script), run_name="__main__")

    def test_busy_backend(self):
        names = ["41909.stl", "80105.stl", "40261.stl", "45809.stl", "1716279.stl"]
        responses = [unavailable(), unavailable()]
        for name in names:
            buf = BytesIO()
            with ZipFile(buf, "w") as archive:
                archive.writestr(name, name.encode())
            buf.seek(0)
            responses.append(buf)
        self.run_build(responses)
        self.assertEqual(self.get.call_count, 7)
        self.assertEqual(self.sleep.call_count, 2)
        for name in names:
            self.assertEqual((self.folder / "site" / name).read_bytes(), name.encode())

    def test_bounded(self):
        with self.assertRaises(HTTPError):
            self.run_build([unavailable() for _ in range(4)])
        self.assertEqual(self.get.call_count, 4)
        self.assertEqual(self.sleep.call_count, 3)

    def test_bad_inputs(self):
        for response, error in [(unavailable(404), HTTPError), (BytesIO(b"broken"), BadZipFile)]:
            with self.assertRaises(error):
                self.run_build([response])
            self.sleep.assert_not_called()
            self.assertFalse((self.folder / "site" / "41909.stl").exists())


if __name__ == "__main__":
    unittest.main()
