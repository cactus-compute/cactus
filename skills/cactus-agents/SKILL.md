---
name: cactus-agents
description: Build on-device tool-calling agents and structured extraction with the Cactus Python SDK (Needle / cactus.Cactus). Use when installing cactus-compute, defining tools, running agent.run or complete, calling cactus.extract, or wiring local agent loops.
---

# Cactus agents (Needle)

Cactus ships as `cactus-compute`. Import as `cactus`. Needle 3 is the on-device text agent; `cactus.Cactus` and `cactus.Needle` are the same class. Inference downloads a small engine and `needle3.cact` weights once from Hugging Face; no JAX is needed for runtime.

## Install

```sh
pip install -U cactus-compute
```

Python 3.9+. Opt out of anonymous usage counts with `CACTUS_TELEMETRY=0` or `DO_NOT_TRACK=1`.

Docs: [Python API](https://cactuscompute.com/blog/needle-python-docs), repo reference [`llms.txt`](../../llms.txt).

## Quick start

```python
import cactus

@cactus.tool
def get_weather(city: str):
    "Get the current weather for a city."
    return {"city": city, "temp_c": 27, "sky": "clear"}

with cactus.Cactus(tools=[get_weather]) as agent:
    print(agent.run("What's the weather in Lagos?")["results"])
```

- `run(query, max_steps=8, ...)` loops: model proposes calls, your functions run, results feed back.
- `complete(text, ...)` is one turn. After tool calls, the next `complete` must send a JSON array of results (one per call, in order), or call `reset()`.
- Off-topic or unsupported requests return empty `function_calls` — there is no free-text chat fallback. Always handle the empty case.

## Tools

Three equivalent forms: `@cactus.tool` functions, Pydantic models (mainly for extraction), or raw JSON-schema dicts. Docstring + type hints become the schema; `Literal[...]` becomes enums. Keep toolsets small and plainly named.

```python
from pydantic import BaseModel

class Invoice(BaseModel):
    vendor: str
    total: float

invoice = cactus.extract("Invoice from Acme Corp, $1,200.00", Invoice)
```

## System facts

Pass environment state as facts (`key: value` pairs or a JSON object), not instructions. Relative dates need a `date:` fact. `auto_date=True` (default) prefixes today's date unless the system already has one.

## Response fields to respect

Each turn is a dict with `type` (`"call"` / `"respond"`), `function_calls`, optional `suppressed_calls`, `reasoning`, `confidence`, and `validation` (including `ungrounded`). `run(..., strict=True)` refuses ungrounded required values. Prefer acting when `confidence` is high; confirm or refuse below your product threshold.

## CLI helpers

```sh
cactus fetch                 # pre-download the engine for this machine
cactus download needle3      # pre-download Needle 3 weights
cactus playground            # local browser UI at http://127.0.0.1:7860
```

Ready-made tool surfaces live in `cactus.environments` (`smart_home`, `media_player`, `productivity`, `wearable`, `kitchen_appliance`, `data_capture`).
