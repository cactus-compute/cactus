import importlib
import io
import json
import urllib.request
from concurrent.futures import Future

import pytest


def test_parse_array_variants():
    from cactus.model.generate import _parse_array

    assert len(_parse_array('[{"query":"q","answers":[]}]')) == 1
    assert len(_parse_array('Sure!\n[{"query":"q","answers":[]}]\nDone.')) == 1
    assert _parse_array("no array at all") == []
    assert _parse_array("[not valid json]") == []

    mixed = '[{"query":"q","answers":[]},{"nope":1},{"query":"only"}]'
    assert len(_parse_array(mixed)) == 1


def test_collect_tools_dedups_by_name():
    from cactus.model.generate import _collect_tools

    examples = [{"tools": [{"name": "a"}, {"name": "b"}]},
                {"tools": [{"name": "a"}, {"name": "c"}]}]
    assert [t["name"] for t in _collect_tools(examples)] == ["a", "b", "c"]


def test_collect_tools_reads_openai_form():
    from cactus.model.generate import _collect_tools

    lights = {"name": "set_lights", "parameters": {"type": "object"}}
    weather = {"name": "get_weather", "parameters": {"type": "object"}}
    examples = [{"messages": [], "tools": [{"type": "function", "function": lights}]},
                {"query": "q", "tools": [weather], "answers": []}]
    assert _collect_tools(examples) == [lights, weather]


def test_generate_examples_attaches_tools(monkeypatch):
    from cactus.model import generate

    tools = [{"name": "f", "parameters": {"type": "object", "properties": {}}}]
    monkeypatch.setattr(generate, "_generate_text",
                        lambda *a, **k: '[{"query":"q","reasoning":"r",'
                                        '"answers":[{"name":"f","arguments":{}}]}]')
    rows = generate.generate_examples(tools, n=1, api_key="test-key")
    assert len(rows) == 1
    assert rows[0]["tools"] == tools


def test_generate_examples_requires_api_key(monkeypatch):
    from cactus.model import generate

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        generate.generate_examples([{"name": "f"}], n=1)


def _capture(monkeypatch, reply):
    calls = []

    def send(request, timeout):
        calls.append(request)
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", send)
    return calls


def test_openrouter_url_is_read_when_generating(monkeypatch):
    from cactus.model import generate

    calls = _capture(monkeypatch, {"choices": [{"message": {"content": "[]"}}]})
    monkeypatch.setenv("OPENROUTER_URL", "https://gateway.example.test/v1/chat")
    generate.generate_examples([], api_key="test-key")
    assert calls[0].full_url == "https://gateway.example.test/v1/chat"
    assert calls[0].get_header("Authorization") == "Bearer test-key"
    assert json.loads(calls[0].data)["model"] == generate.DEFAULT_MODEL


@pytest.mark.parametrize("reason", ["length", "content_filter", "error"])
def test_rejects_unfinished_batches_even_if_the_array_parses(monkeypatch, reason):
    from cactus.model import generate

    choice = {"message": {"content": '[{"query":"partial","answers":[]}]'}}
    reply = {"choices": [choice]}
    if reason == "error":
        reply["error"] = {"message": "private provider detail"}
    else:
        choice["finish_reason"] = reason
    _capture(monkeypatch, reply)
    with pytest.raises(RuntimeError, match="generation") as exc:
        generate.generate_examples([], api_key="test-key")
    assert "private provider detail" not in str(exc.value)


def test_ready_batches_are_counted_before_requesting_more(monkeypatch):
    from cactus.model import generate

    submitted = []

    class ReadyPool(generate.ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            submitted.append(fn)
            future = Future()
            future.set_result(fn(*args, **kwargs))
            return future

    monkeypatch.setattr(generate, "ThreadPoolExecutor", ReadyPool)
    monkeypatch.setattr(generate, "generate_examples", _unique_generator())
    rows = generate.generate_dataset([], 4, batch_size=2, workers=2, api_key="fixture")
    assert len(rows) == 4
    assert len(submitted) == 2


def _unique_generator():
    counter = {"i": 0}

    def fake(tools, n=1, **k):
        rows = []
        for _ in range(n):
            counter["i"] += 1
            rows.append({"tools": tools, "query": "gen %d" % counter["i"], "answers": []})
        return rows
    return fake


def test_generate_dataset_hits_target_concurrently(monkeypatch):
    from cactus.model import generate

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(generate, "generate_examples", _unique_generator())
    rows = generate.generate_dataset([{"name": "f"}], 10, batch_size=3, workers=4)
    assert len(rows) == 10
    assert len({generate._dedup_key(r) for r in rows}) == 10


def test_generate_dataset_dedups_and_terminates(monkeypatch):
    from cactus.model import generate

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(generate, "generate_examples",
                        lambda tools, n=1, **k: [{"tools": tools, "query": "same", "answers": []}])
    rows = generate.generate_dataset([{"name": "f"}], 5, batch_size=1, workers=2)
    assert len(rows) == 1


def test_generate_dataset_retries_a_failed_batch_for_small_targets(monkeypatch):
    from cactus.model import generate

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    unique, calls = _unique_generator(), []

    def flaky(tools, n=1, **k):
        calls.append(n)
        if len(calls) == 1:
            raise RuntimeError("HTTP Error 502: Bad Gateway")
        return unique(tools, n)

    monkeypatch.setattr(generate, "generate_examples", flaky)
    rows = generate.generate_dataset([{"name": "f"}], 10, batch_size=25, workers=1)
    assert len(rows) == 10


def test_augment_jsonl_appends_generated(monkeypatch, tmp_path):
    from cactus.model import generate

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    tools = [{"name": "f", "parameters": {"type": "object", "properties": {}}}]
    src = tmp_path / "seed.jsonl"
    with open(src, "w") as handle:
        handle.write(json.dumps({"tools": tools, "query": "seed", "answers": []}) + "\n")

    monkeypatch.setattr(generate, "generate_examples", _unique_generator())
    out = generate.augment_jsonl(str(src), num_samples=3, out_path=str(tmp_path / "out.jsonl"))
    lines = [line for line in open(out) if line.strip()]
    assert len(lines) == 1 + 3


def test_generating_data_needs_no_training_dependencies(monkeypatch):
    import sys

    for name in ("numpy", "sentencepiece", "jax"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, "cactus.model.generate", raising=False)
    generate = importlib.import_module("cactus.model.generate")

    assert len(generate._parse_array('[{"query":"q","answers":[]}]')) == 1


@pytest.mark.parametrize("name,endpoint", [
    ("gpt-6.3-astra", "responses"),
    ("claude-opus-5-6", "chat/completions"),
    ("gemini-4-argon", "chat/completions"),
])
def test_xindu_generation_uses_its_own_key_and_model(monkeypatch, name, endpoint):
    from cactus.model import generate

    monkeypatch.setenv("OPENROUTER_URL", "https://other.example.test/v1/chat/completions")
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-key")
    monkeypatch.setenv("XINDU_API_KEY", " xindu-test ")
    text = '[{"query":"lights","answers":[]}]'
    if endpoint == "responses":
        reply = {"status": "completed", "error": None, "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": text}]},
        ]}
    else:
        reply = {"error": None, "choices": [{"finish_reason": "stop", "message": {"content": text}}]}
    calls = _capture(monkeypatch, reply)
    rows = generate.generate_examples([], provider="xindu", model=name)
    assert [row["query"] for row in rows] == ["lights"]
    request, = calls
    assert request.full_url == "https://xindu.xyz/v1/" + endpoint
    assert request.get_header("Authorization") == "Bearer xindu-test"
    assert not request.has_header("Http-referer")
    payload = json.loads(request.data)
    assert payload["model"] == name
    messages = payload["input" if endpoint == "responses" else "messages"]
    assert [m["role"] for m in messages] == ["system", "user"]


def test_xindu_rejects_incomplete_responses(monkeypatch):
    from cactus.model import generate

    _capture(monkeypatch, {"status": "incomplete", "output": []})
    with pytest.raises(RuntimeError, match="stopped"):
        generate.generate_examples([], provider="xindu", api_key="test-only")


@pytest.mark.parametrize("provider,variable,other", [
    ("xindu", "XINDU_API_KEY", "OPENROUTER_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY", "XINDU_API_KEY"),
])
def test_wrong_key_stops_before_submitting(monkeypatch, provider, variable, other):
    from cactus.model import generate

    monkeypatch.setenv(variable, "  ")
    monkeypatch.setenv(other, "other-key")
    calls = _capture(monkeypatch, {})
    with pytest.raises(RuntimeError, match=variable):
        generate.generate_dataset([], 1, provider=provider)
    assert not calls


def test_generate_data_cli_keeps_openrouter_default_and_passes_xindu_to_augment(tmp_path, monkeypatch):
    from cactus.cli.parser import parser
    from cactus.model import generate

    cli = parser()
    assert cli.parse_args(["finetune", "data.jsonl"]).provider == "openrouter"
    assert cli.parse_args(["generate-data"]).provider == "openrouter"
    monkeypatch.setenv("XINDU_API_KEY", "test-only")
    seed = tmp_path / "seed.jsonl"
    seed.write_text(json.dumps({"tools": [{"name": "f"}], "query": "seed", "answers": []}))
    out = tmp_path / "out.jsonl"
    sample = '[{"query":"new","answers":[]}]'
    calls = _capture(monkeypatch, {"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": sample}]},
    ]})
    generate.generate_main(cli.parse_args([
        "generate-data", "--provider", "xindu", "--augment", str(seed),
        "--output", str(out), "--num-samples", "1",
    ]))
    assert [json.loads(line)["query"] for line in out.read_text().splitlines()] == ["seed", "new"]
    assert json.loads(calls[0].data)["model"] == "gpt-6.3-astra"
