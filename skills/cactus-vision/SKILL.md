---
name: cactus-vision
description: Describe images and extract structured fields with Cactus Mirage (cactus.Mirage, cactus.describe, cactus mirage CLI). Use for local image understanding, OCR-style text, masks, or constrained form fill.
---

# Cactus vision (Mirage)

Mirage loads on the shared Cactus engine. Weights come from Hugging Face (`Cactus-Compute/mirage`) on first use. Images may be file paths, encoded bytes, Pillow images, RGB uint8 arrays `(H, W, 3)`, or packed RGB bytes with explicit `width` and `height`.

## Install

```sh
pip install -U cactus-compute
```

Pillow is a runtime dependency of the package.

## Python API

```python
import cactus
from cactus import Mirage

print(cactus.Mirage().describe("photo.png"))
# or
print(cactus.describe("photo.png"))

vision = Mirage()
result = vision.describe(
    "photo.png",
    sections=["objects", "text"],
    fields=["bbox", "mask"],
)
result = vision.extract("photo.png", {"animal": {"enum": ["dog", "cat"]}})
```

Useful settings: `sections`, `fields`, `conf`, `text_conf`, `max_objects`, `max_text_lines`, `max_tokens`, `mask_format`, `nms`, `form`. `extract(image, form, **settings)` fills an ordered form whose fields use `enum`, bounded `integer`, `string`, or `x-source` box references.

Object `id` values name an entity across instances; `relations` / `events` refer to that entity. The text reader covers Latin script only (printable ASCII plus the Latin ranges documented in `llms.txt`).

## Audio + tools

For tool calling from speech, pass audio into the text agent (not Mirage):

```python
agent.complete(audio="clip.wav", language="en")
```

Text and audio are mutually exclusive on one turn. The result includes `audio_text` plus the usual tool-call envelope.

## CLI

```sh
cactus mirage describe photo.png
cactus mirage extract photo.png   # with form options from --help
cactus download mirage
```

## MLX vision note

On Apple silicon with `cactus-compute[mlx]`, `cactus-mlx generate --image photo.jpg` uses vision-capable CQ checkpoints. That path is separate from Mirage; Mirage remains the portable vision API above.
