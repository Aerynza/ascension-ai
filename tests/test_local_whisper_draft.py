"""Fast safety checks. No model files or audio downloads are required."""
from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
import wave

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "local_whisper_draft.py"
spec = importlib.util.spec_from_file_location("local_whisper_draft", SCRIPT)
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)


class TestLocalSpeechDraft(unittest.TestCase):
    def test_unconfirmed_text_never_executes(self):
        result = local.draft(lambda _: "Do not send this message", b"\0\0")
        self.assertEqual(result, {"status": "draft", "text": "Do not send this message",
                                 "requires_user_confirmation": True, "actions_executed": False})

    def test_empty_text_is_not_a_draft(self):
        result = local.draft(lambda _: "", b"\0\0")
        self.assertEqual(result['status'], "no_transcript")
        self.assertFalse(result['requires_user_confirmation'])
        self.assertFalse(result['actions_executed'])

    def test_zero_and_non_pcm_formats_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.wav"
            for n_samples, n_channels, width, rate in [(0,1,2,16000), (120,2,2,16000), (120,1,1,16000), (120,1,2,8000)]:
                with self.subTest(n_samples=n_samples, n_channels=n_channels, width=width, rate=rate):
                    with wave.open(str(path), "wb") as audio:
                        audio.setparams((n_channels, width, rate, 0, "NONE", "not compressed"))
                        audio.writeframes(bytes(n_samples * n_channels * width))
                    with self.assertRaises(ValueError):
                        local.read_pcm(path)

    def test_source_bytes_are_returned_without_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.wav"
            frames = bytes([10,20,30,40])
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(frames)
            self.assertEqual(local.read_pcm(path), frames)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "truncated"):
                local.read_pcm(path)

    def test_oversized_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "long.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes((local.MAX_SAMPLE_COUNT + 1) * 2))
            with self.assertRaisesRegex(ValueError, "at most"):
                local.read_pcm(path)

    def test_wrong_hash_and_unexpected_extra_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "model"
            weights.mkdir()
            pin = Path(tmp) / "pin.json"
            fake_bytes = b"fixture"
            pin.write_text(json.dumps({"artifacts": {"fixture": hashlib.sha256(fake_bytes).hexdigest()}}))
            with patch.object(local, "PIN", pin):
                (weights / "fixture").write_bytes(fake_bytes)
                self.assertEqual(local.verify_artifacts(weights), weights)
                (weights / "extra").touch()
                with self.assertRaisesRegex(ValueError, "exactly"):
                    local.verify_artifacts(weights)
                (weights / "extra").unlink()
                (weights / "fixture").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "verification"):
                    local.verify_artifacts(weights)


if __name__ == "__main__":
    unittest.main()
