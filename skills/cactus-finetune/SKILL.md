---
name: cactus-finetune
description: Fine-tune and export Cactus Needle or Whistle models (cactus finetune/build, whistle finetune/build, platform API). Use when training LoRA adapters, generating JSONL data, building .cact archives, or using the hosted Cactus platform.
---

# Cactus fine-tuning and export

Runtime inference does **not** need JAX. Training and export need the train extra:

```sh
pip install -U 'cactus-compute[train]'
# GPU: [train,gpu]   Apple Silicon JAX: [train,metal]
```

Weights for agents are `.cact` archives from `cactus build`, not raw `.safetensors` checkpoints. Checkpoints/adapters must be `.safetensors` (pickle is rejected).

## Needle (text agent) — local LoRA

JSONL, one example per line (`reasoning` optional; off-topic uses `"answers": []`):

```json
{"query": "dim the kitchen to 10", "tools": [{"name": "set_lights", "parameters": {"type": "object", "properties": {"room": {"type": "string"}, "brightness": {"type": "integer"}}, "required": ["room"]}}], "answers": [{"name": "set_lights", "arguments": {"room": "kitchen", "brightness": 10}}]}
```

```sh
export OPENROUTER_API_KEY=sk-or-...   # only if using --generate
cactus generate-data --tools my_tools.json --num-samples 500 --output data.jsonl
cactus finetune data.jsonl --epochs 3 --generate 300
cactus build checkpoints/needle3.safetensors --lora checkpoints/needle_lora.safetensors --out my.cact
```

```python
agent = cactus.Cactus(weights="my.cact", tools=[...])
agent.run("...")
```

Useful flags: `--lora-rank`, `--lora-alpha`, `--lr`, `--batch-size`, `--max-len`, `--val-split`, `--checkpoint`, `--checkpoint-dir`, `--out`, `--generate`, `--model`, `--workers`. `build --layers N` exports a depth rung (default 20). `build --upload` needs `CACTUS_HF_REPO`.

## Whistle (speech) — local LoRA

Three JSONL files (train / validation / test); `audio` paths are relative to the file:

```json
{"audio": "clips/0001.wav", "text": "Quero reservar uma mesa para dois.", "language": "pt"}
```

```sh
cactus whistle finetune train.jsonl validation.jsonl test.jsonl --tokens tokens.txt
cactus whistle build checkpoints/whistle_cq4.safetensors --lora checkpoints/whistle_lora.safetensors --out my.cact
```

```python
cactus.transcribe("clip.wav", weights="my.cact")
```

## Hosted platform

API key from https://cactuscompute.com/dashboard/api-keys → `CACTUS_API_KEY`. Ask before `finetune` / `generate` (they spend allowance at submission).

```sh
cactus platform finetune train.jsonl validation.jsonl test.jsonl
cactus platform generate --tools tools.json --examples 1000
cactus platform jobs | models | files | billing
cactus download model-<id> [--depth N]
```

```python
from cactus.platform import Platform, PlatformError

client = Platform()
job = client.wait(client.finetune(["train.jsonl"], ["validation.jsonl"], ["test.jsonl"], max_depth=20))
client.download(job["fine_tuned_model"], "models")
```

Reference: https://cactuscompute.com/llms/api and the fine-tuning guides linked from the README.
