"""Exercise the model download entry point without model bytes or network."""
import contextlib
import io
import json
import os
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
MANIFEST = {
    "starter": {"filename": "starter.gguf", "size_bytes": 10, "sha256": "a" * 64, "label": "Seed"},
    "pro_v231": {"filename": "v231.gguf", "size_bytes": 100, "sha256": "b" * 64,
                 "label": "Pro", "download_url": "https://example.invalid/model"},
}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DownloadProfileWiring(unittest.TestCase):
    def setUp(self):
        self.paths = []
        preflight = load_script("model_deploy_preflight")
        hub = ModuleType("huggingface_hub")
        hub.hf_hub_download = Mock(side_effect=AssertionError("Unexpected hub access"))
        with patch.dict(sys.modules, {"model_deploy_preflight": preflight, "huggingface_hub": hub}):
            self.downloader = load_script("download_model")
        self.root = self.downloader.ROOT
        self.target = self.downloader.MODELS_DIR / "v231.gguf"
        self.slow_download = Mock(return_value=self.target)
        self.downloader.download_url = self.slow_download

    def run_download(self, env):
        def read(path, **_):
            self.paths.append(path.name)
            if path.name == "model_profiles.json":
                return json.dumps(MANIFEST)
            if path.name == "profile_aliases.json":
                return json.dumps({"candidate": "pro_v231"})
            raise AssertionError("Unexpected config read")
        output = io.StringIO()
        with (patch.dict(os.environ, env, clear=True), patch.object(Path, "read_text", read),
              patch.object(Path, "is_file", lambda path: path.name == "profile_aliases.json"),
              patch.object(Path, "mkdir"), patch.object(Path, "stat", return_value=Mock(st_size=100)),
              contextlib.redirect_stdout(output)):
            self.downloader.main()
        return json.loads(output.getvalue())

    def test_canonical_profile_alias_downloads_the_preflight_artifact_once(self):
        report = self.run_download({"AERYNZA_MODEL_PROFILE": " CANDIDATE ",
                                    "AERYNZA_AI_RAM_BUDGET_BYTES": "100", "RENDER": "true"})
        self.slow_download.assert_called_once_with("https://example.invalid/model", self.target, "b" * 64)
        self.assertEqual((report["requested_profile"], report["profile"]), ("candidate", "pro_v231"))
        self.assertEqual(self.paths, ["model_profiles.json", "profile_aliases.json"])

    def test_legacy_profile_keeps_its_existing_precedence(self):
        report = self.run_download({"ASCENSION_MODEL_PROFILE": "PRO_V231", "AERYNZA_MODEL_PROFILE": "starter"})
        self.assertEqual(report["profile"], "pro_v231")
        self.assertEqual(self.paths, ["model_profiles.json", "profile_aliases.json"])

    def test_insufficient_budget_never_calls_a_provider(self):
        with self.assertRaisesRegex(SystemExit, "larger than available"):
            self.run_download({"AERYNZA_MODEL_PROFILE": "candidate", "AERYNZA_AI_RAM_BUDGET_BYTES": "99"})
        self.slow_download.assert_not_called()
        self.downloader.hf_hub_download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
