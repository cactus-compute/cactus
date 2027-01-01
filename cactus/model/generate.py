import concurrent.futures
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-flash-latest"
PROVIDERS = {
    "openrouter": ("OPENROUTER_API_KEY", DEFAULT_MODEL),
    "xindu": ("XINDU_API_KEY", "gpt-6.3-astra"),
}

_GEN_SYSTEM = (
    "You generate training data for a tool-calling and extraction model. Given a "
    "set of tool or record schemas, produce realistic, diverse inputs paired with "
    "the exact calls that satisfy them. Return only JSON."
)

_GEN_TEMPLATE = """Schemas available (JSON):
{tools}

Produce {n} varied examples as a JSON array. Each element is an object:
  {{"query": "<a natural user request to act on, or a passage of text to extract from>",
    "reasoning": "<one short line deriving each argument from its source span in the query>",
    "answers": [{{"name": "<schema name>", "arguments": {{...}}}}]}}

Rules:
- Use only the schemas above; arguments must match them exactly and contain only
  values evidenced in the query.
- For an action tool the query is a command. For a record/extraction schema (its
  fields describe an entity), the query is a natural passage that contains those
  fields and the call extracts them.
- Cover single-call, multi-call, and about {refusals} off-topic inputs that no
  schema can serve (for those, "answers" is []).
- Vary phrasing, values, and which schemas are used. Return ONLY the JSON array."""


def _settings(provider, model, api_key):
    variable, default_model = PROVIDERS[provider]
    key = (api_key or os.environ.get(variable, "")).strip()
    if not key:
        raise RuntimeError(f"set {variable} to generate data")
    return model or default_model, key


def _generate_text(messages, model, api_key, provider):
    headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}
    responses = provider == "xindu" and model == "gpt-6.3-astra"
    if provider == "openrouter":
        url = os.environ.get("OPENROUTER_URL", OPENROUTER_URL)
        headers["HTTP-Referer"] = "https://github.com/cactus-compute/cactus"
        headers["X-Title"] = "cactus"
    else:
        url = "https://xindu.xyz/v1/" + ("responses" if responses else "chat/completions")
    body = ({"model": model, "input": messages} if responses else
            {"model": model, "messages": messages, "temperature": 0.9})
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        reply = json.load(response)
    if reply.get("error") is not None:
        raise RuntimeError("data generation failed")
    if responses:
        if reply["status"] != "completed":
            raise RuntimeError("data generation stopped before the batch was complete")
        return "".join(part["text"] for item in reply["output"] if item["type"] == "message"
                       for part in item["content"] if part["type"] == "output_text")
    choice = reply["choices"][0]
    if choice.get("finish_reason") in ("length", "content_filter"):
        raise RuntimeError("data generation stopped before the batch was complete")
    return choice["message"]["content"]


def _parse_array(text):
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        rows = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    return [r for r in rows if isinstance(r, dict) and "query" in r and "answers" in r]


def generate_examples(tools, n=25, model=None, api_key=None, refusals=3, provider="openrouter"):
    model, api_key = _settings(provider, model, api_key)
    tools_json = tools if isinstance(tools, str) else json.dumps(tools, indent=2)
    prompt = _GEN_TEMPLATE.format(tools=tools_json, n=n, refusals=refusals)
    text = _generate_text([{"role": "system", "content": _GEN_SYSTEM},
                           {"role": "user", "content": prompt}], model, api_key, provider)
    rows = _parse_array(text)
    for row in rows:
        row.setdefault("tools", tools if isinstance(tools, list) else json.loads(tools))
    return rows


def _dedup_key(example):
    answers = example.get("answers", example.get("function_calls", []))
    return (example.get("query", "").strip().lower(), json.dumps(answers, sort_keys=True))


def generate_dataset(tools, num_samples, model=None, batch_size=25,
                     api_key=None, workers=8, progress=None, provider="openrouter"):
    model, api_key = _settings(provider, model, api_key)

    target = int(num_samples * 1.3)
    batches = max(1, -(-target // batch_size))
    max_submissions = 3 * batches
    seen, rows, failed, submitted = set(), [], 0, 0
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = set()

    def _submit():
        nonlocal submitted
        pending.add(pool.submit(generate_examples, tools, batch_size,
                                model=model, api_key=api_key, provider=provider))
        submitted += 1

    for _ in range(min(workers, batches)):
        _submit()

    try:
        while pending and len(rows) < num_samples:
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                try:
                    for example in future.result():
                        key = _dedup_key(example)
                        if key not in seen:
                            seen.add(key)
                            rows.append(example)
                except Exception as exc:
                    failed += 1
                    print(f"  {'failed':<9} {exc}", flush=True)
            # Count every ready result before ordering another paid batch.
            if len(rows) < num_samples:
                for _ in range(min(len(done), max_submissions - submitted)):
                    _submit()
            done_count = min(len(rows), num_samples)
            if progress:
                progress(done_count, num_samples)
            else:
                print(f"  {'generated':<9} {done_count}/{num_samples}  failed {failed}", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    return rows[:num_samples]


def _collect_tools(examples):
    seen, tools = set(), []
    for example in examples:
        for tool in example.get("tools", []):
            tool = tool.get("function", tool)
            name = tool.get("name")
            if name and name not in seen:
                seen.add(name)
                tools.append(tool)
    return tools


def augment_jsonl(path, num_samples, model=None, batch_size=25, out_path=None, workers=8,
                  provider="openrouter"):
    with open(path, encoding="utf-8") as handle:
        examples = [json.loads(line) for line in handle if line.strip()]
    tools = _collect_tools(examples)
    if not tools:
        raise RuntimeError("no tool schemas found in " + path)
    out_path = out_path or path.replace(".jsonl", "") + ".augmented.jsonl"
    generated = generate_dataset(tools, num_samples, model=model, provider=provider,
                                 batch_size=batch_size, workers=workers)
    with open(out_path, "w", encoding="utf-8") as handle:
        for example in examples + generated:
            handle.write(json.dumps(example) + "\n")
    print(f"  {'wrote':<9} {len(examples) + len(generated)} examples  {out_path}")
    return out_path


def generate_main(args):
    provider = getattr(args, "provider", "openrouter")
    workers = getattr(args, "workers", 8)
    if args.tools:
        with open(args.tools, encoding="utf-8") as handle:
            tools = json.load(handle)
        out = args.output or "needle_data.jsonl"
        rows = generate_dataset(tools, args.num_samples, model=args.model, provider=provider,
                                batch_size=args.batch_size, workers=workers)
        with open(out, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        print(f"  {'wrote':<9} {len(rows)} examples  {out}")
    elif args.augment:
        augment_jsonl(args.augment, args.num_samples, model=args.model, provider=provider,
                      batch_size=args.batch_size, out_path=args.output, workers=workers)
    else:
        raise SystemExit("pass --tools <schemas.json> or --augment <data.jsonl>")
