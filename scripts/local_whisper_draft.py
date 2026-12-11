#!/usr/bin/env python3
"""Private local ASR: short English WAV in, unconfirmed transcript out.

No listening, retention, telemetry, tool calls or remote fallback. Download is
an explicit setup step; this runtime uses only locally verified artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import wave

PIN = Path(__file__).with_name("whisper-base-en-lock.json")
MAX_SECONDS = 15
SAMPLE_RATE = 16_000
MAX_SAMPLE_COUNT = MAX_SECONDS * SAMPLE_RATE


def verify_artifacts(directory):
    directory = Path(directory).resolve(strict=True)
    pinned = json.loads(PIN.read_text(encoding="utf-8"))["artifacts"]
    if set(p.name for p in directory.iterdir()) != set(pinned):
        raise ValueError("Model directory must contain exactly the pinned artifacts.")
    for name, expected in pinned.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Model artifact failed verification: {name}")
    return directory


def read_pcm(path):
    """Reject invalid, truncated or oversized input before running the model."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_SAMPLE_COUNT * 2 + 64_000:
        raise ValueError("Provide a WAV file no longer than 15 seconds.")
    try:
        with wave.open(str(path), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                    audio.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
                raise ValueError("Expected mono 16 kHz signed 16-bit PCM WAV.")
            frames = audio.getnframes()
            if not 0 < frames <= MAX_SAMPLE_COUNT:
                raise ValueError("Audio length must be greater than zero and at most 15 seconds.")
            samples = audio.readframes(frames)
            if len(samples) != 2 * frames:
                raise ValueError("WAV audio is truncated.")
    except (EOFError, wave.Error) as exc:
        raise ValueError("Invalid WAV file.") from exc
    return samples


def make_transcriber(directory):
    directory = verify_artifacts(directory)
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(2)
    processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, use_safetensors=True,
    ).cpu().eval()

    def transcribe(samples):
        pcm = np.frombuffer(samples, dtype="<i2").astype(np.float32) / 32768.0
        # Digital silence can otherwise produce a convincing invented phrase.
        # This is a conservative silence floor, not a speech/noise classifier.
        if np.sqrt(np.mean(pcm * pcm)) < 1e-4:
            return ""
        features = processor(pcm, sampling_rate=SAMPLE_RATE,
                             return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            ids = model.generate(**features, do_sample=False, max_new_tokens=96)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    return transcribe


def draft(model, samples):
    text = model(samples)
    return {
        "status": "draft" if text else "no_transcript",
        "text": text,
        "requires_user_confirmation": bool(text),
        "actions_executed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    try:
        # Reject malformed inputs before loading any weights.
        samples = read_pcm(args.audio)
        print(json.dumps(draft(make_transcriber(args.model_dir), samples),
                         ensure_ascii=False))
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"Local speech draft unavailable: {exc}\n")


if __name__ == "__main__":
    main()
