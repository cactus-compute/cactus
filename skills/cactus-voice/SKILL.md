---
name: cactus-voice
description: Transcribe speech with Cactus Whistle (cactus.transcribe, cactus.stream, cactus whistle CLI). Use for local speech-to-text, word timestamps, keywords, microphone capture, or comparing Whistle to Whisper/Moonshine.
---

# Cactus voice (Whistle)

Whistle runs on the same local engine as Needle. Languages: English, German, French, Spanish, Italian, Dutch, Polish (`en de fr es it nl pl`). Weights (`whistle.cact`) download from `Cactus-Compute/whistle` on first use.

## Install

```sh
pip install -U cactus-compute
# optional: other sample rates or microphone capture
pip install -U 'cactus-compute[mic]'
# optional: side-by-side Whisper / Moonshine compare
pip install -U 'cactus-compute[mic,compare]'
```

## Python API

```python
import cactus

print(cactus.transcribe("clip.wav")["text"])

result = cactus.transcribe(
    "clip.wav",
    language="en",          # or None to detect
    keywords=["Siobhan"],   # list or newline-separated string
    word_timestamps=True,
)
# result: text, language, ttft_ms, decode_tps; words[] with start/end/probability when timestamps are on
```

Audio is a **16 kHz WAV path** or 16 kHz mono float samples in `[-1, 1]`. Other sample rates need the `[mic]` extra (soxr). Silence/steady noise yields empty text; put VAD or a wake word in front of always-on mics.

Streaming (no length limit); `chunks` are ~1 s buffers of 16 kHz mono floats:

```python
for step in cactus.stream(chunks, language="en"):
    # committed text/words, pending tail, language, received, pass_ms
    ...
```

Object form for reuse or tuned weights:

```python
whistle = cactus.Whistle(weights="my.cact")  # optional local .cact
whistle.transcribe("clip.wav")
whistle.embed(audio)  # encoder frames (~80 ms each), flattened
```

Override cached weights with `CACTUS_WHISTLE_WEIGHTS`; override the engine with `CACTUS_LIB_PATH`.

## CLI

```sh
cactus whistle playground [clip.wav] [--language en] [--keywords "..."] [--word-timestamps]
cactus whistle compare [clip.wav]          # needs [mic,compare]
cactus download whistle
```

In the playground: Enter to record/stop; `/language`, `/keywords`, `/timestamps`, `/file`, `/stream` change mode. Mic recording needs `[mic]`.

## Fine-tune path

See the `cactus-finetune` skill: `cactus whistle finetune` / `cactus whistle build`, then `cactus.transcribe(..., weights="my.cact")`.
