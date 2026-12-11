# Private local speech-draft evaluation

This is a developer-only CLI, not a public Minion, hosted endpoint, voice release,
or replacement for the serving Aerynza model. It turns one explicitly supplied
short English WAV into editable draft text; it does not accept, send, buy, schedule,
or write anything on the user's behalf. It has no microphone access, storage,
API key, model download at runtime, or cloud fallback. Nothing here trains AP.

The selected local evaluation profile is OpenAI Whisper base.en (Apache-2.0).
Download the 11 named files from the exact revision in
`scripts/whisper-base-en-lock.json` into a dedicated local directory yourself or
using your approved Hugging Face tool. The runner checks all SHA-256 values on each
load, refuses extra files, and uses safetensors on CPU. Do not commit weights or
any actual audio. Official model card: https://huggingface.co/openai/whisper-base.en
and upstream Whisper: https://github.com/openai/whisper.

Reproduction tested with Python 3.11, PyTorch 2.6.0 CPU, Transformers 4.57.6 and
their compatible NumPy and safetensors dependencies. Required input is a PCM WAV
with one channel, signed 16-bit samples, 16 kHz, and at most 15 seconds.

```sh
python -m unittest discover -s tests -p 'test_local_whisper_draft.py'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/local_whisper_draft.py --model-dir /path/to/pinned-model sample.wav
```

## Evidence and decision

Six synthetic English prompts generated using ffmpeg's flite filter (voices
slt, kal and awb) and one silent control on local CPU, no network inference.
Four of six base.en drafts were correct after case/punctuation normalization,
including both negation prompts. However, it turned “last bus” into “last boss”
and changed words in an appointment request. Tiny.en made larger errors; small.en
changed “early” to “late” and dropped the appointment. All returned no transcript
for digital silence with the runtime silence check. Synthetic voices are not
human-voice, noise, accent, accessibility, or device acceptance.

On this CPU, base.en load took 3.95s and warmed clips took 0.49–0.57s;
peak process RSS was 792 MiB, with approximately 281 MiB of model artifacts.
Small.en took 1.61–1.92s per clip and peaked at 1.54 GiB. Do not route this
to the existing low-memory hosted worker or into AP's decision flow. Keep it
in the local evaluation stack only. Promotion requires challenging held-out
voices and exact preservation of negation, times, proper names and constraints.
Even after promotion, send only user-confirmed text into any action workflow.
