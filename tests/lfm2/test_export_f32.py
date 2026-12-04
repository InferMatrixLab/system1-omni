import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "recipe/lfm2/export_f32.py"
SPEC = importlib.util.spec_from_file_location("lfm2_export_f32", SCRIPT)
export_f32 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(export_f32)


class ExportVerificationTests(unittest.TestCase):
    def setUp(self):
        self.artifact = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weights = self.artifact / export_f32.WEIGHTS
        weights.write_bytes(b"test weight file")
        self.profile = json.loads(export_f32.PROFILE.read_text(encoding="utf-8"))
        self.files = {export_f32.WEIGHTS: export_f32.identity(weights)}
        (self.artifact / "manifest.json").write_text(json.dumps({
            "format": export_f32.FORMAT,
            "profile": self.profile,
            "files": self.files,
        }), encoding="utf-8")

    def test_manifest_cannot_replace_the_pinned_weight_digest(self):
        with patch.object(export_f32, "verify_values", return_value={}) as verify_values:
            with self.assertRaisesRegex(ValueError, "pinned F32 weight hash"):
                export_f32.verify(self.artifact, self.artifact, self.profile, {})
            verify_values.assert_not_called()

    def test_matching_weight_digest_still_requires_value_verification(self):
        digest_pin = self.artifact / "weights.sha256"
        digest_pin.write_text(self.files[export_f32.WEIGHTS]["sha256"] + "\n", encoding="ascii")
        with patch.object(export_f32, "WEIGHTS_SHA256", digest_pin):
            with patch.object(export_f32, "verify_values", return_value={}) as verify_values:
                report = export_f32.verify(self.artifact, self.artifact, self.profile, {})
                verify_values.assert_called_once_with(self.artifact, self.artifact)
        self.assertEqual(report["files"], self.files)
