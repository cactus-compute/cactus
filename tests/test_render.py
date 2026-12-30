import json

import numpy as np
import pytest

from conftest import requires_engine

pytestmark = requires_engine


@pytest.fixture(scope="module")
def tok():
    from cactus.model.tokenizer import get_tokenizer
    return get_tokenizer(8192)


def test_render_example_markers():
    from cactus.model.finetune import render_example
    from cactus.model.tokenizer import IM_START, TOOLS_START, TOOL_CALL_START, THINK_START

    example = {"tools": [{"name": "f", "parameters": {"type": "object", "properties": {}}}],
               "query": "do the thing", "reasoning": "because reasons",
               "answers": [{"name": "f", "arguments": {}}]}
    pieces, target, valid = render_example(example)
    prompt = "".join(pieces)
    assert valid
    assert IM_START in prompt
    assert TOOLS_START in prompt
    assert "do the thing" in prompt
    assert THINK_START in target
    assert "because reasons" in target
    assert TOOL_CALL_START in target
    assert '"name":"f"' in target


def test_render_example_matches_training_template():
    from cactus.model.finetune import render_example
    from cactus.model.tokenizer import (IM_END, THINK_START, THINK_END,
                                        TOOL_CALL_START, TOOL_CALL_END)

    example = {"tools": [], "query": "q", "reasoning": "'q' -> f",
               "answers": [{"name": "f", "arguments": {}}]}
    _, target, _ = render_example(example)
    assert target == (THINK_START + "\n'q' -> f\n" + THINK_END + "\n"
                      + TOOL_CALL_START + '[{"name":"f","arguments":{}}]'
                      + TOOL_CALL_END + IM_END)


def test_render_example_empty_reasoning_omits_think():
    from cactus.model.finetune import render_example
    from cactus.model.tokenizer import THINK_START, TOOL_CALL_START

    for example in ({"tools": [], "query": "q", "answers": []},
                    {"tools": [], "query": "q", "reasoning": "", "answers": []},
                    {"tools": [], "query": "q", "reasoning": None, "answers": []},
                    {"tools": [], "query": "q", "reasoning": "  ", "answers": []}):
        _, target, _ = render_example(example)
        assert THINK_START not in target
        assert target.startswith(TOOL_CALL_START)


def test_render_example_keeps_unicode():
    from cactus.model.finetune import render_example

    example = {"tools": [{"name": "f", "parameters": {"type": "object", "properties": {
                   "name": {"type": "string", "description": "café"}}}}],
               "query": "add Tomás",
               "answers": [{"name": "f", "arguments": {"name": "Tomás"}}]}
    pieces, target, _ = render_example(example)
    assert "café" in "".join(pieces)
    assert '"Tomás"' in target


def test_render_example_accepts_function_calls_alias():
    from cactus.model.finetune import render_example
    example = {"tools": [], "query": "hi",
               "function_calls": [{"name": "g", "arguments": {"x": 1}}]}
    _, target, _ = render_example(example)
    assert '"name":"g"' in target


def test_encode_loss_mask_targets_only(tok):
    from cactus.model.finetune import _encode, render_example
    from cactus.model.tokenizer import BOS_ID

    example = {"tools": [{"name": "f", "parameters": {"type": "object", "properties": {}}}],
               "query": "hello", "answers": [{"name": "f", "arguments": {}}]}
    ids, mask = _encode(tok, example)

    assert len(ids) == len(mask)
    assert ids[0] == BOS_ID
    assert mask[0] == 0.0
    assert any(m == 1.0 for m in mask)

    _, target, _ = render_example(example)
    assert sum(1 for m in mask if m == 1.0) == len(tok.encode(target)) + 1


def test_fit_max_len_buckets(tok, tmp_path):
    from cactus.model.finetune import fit_max_len

    path = tmp_path / "data.jsonl"
    with open(path, "w") as handle:
        handle.write(json.dumps({"tools": [], "query": "short", "answers": []}) + "\n")

    assert fit_max_len(str(path), tok, 1024) == 128
    assert fit_max_len(str(path), tok, 64) == 64


def test_load_jsonl_shapes_and_skips_invalid(tok, tmp_path):
    from cactus.model.finetune import load_jsonl

    path = tmp_path / "data.jsonl"
    rows = [
        {"tools": [], "query": "a", "answers": []},
        {"tools": [], "query": "b", "answers": []},
        {"tools": [], "reasoning": "no query here"},
        {"tools": [{"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}],
         "query": "c", "answers": [{"name": "f", "arguments": {"n": "seven"}}]},
    ]
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
        handle.write("\n")

    seqs, masks, _ = load_jsonl(str(path), tok, max_len=32)
    assert seqs.shape == (2, 32)
    assert masks.shape == (2, 32)
    assert seqs.dtype == np.int32
    assert masks.dtype == np.float32


def test_examples_are_rendered_as_the_engine_shows_and_decodes_them():
    from cactus.model.finetune import render_example
    from cactus.model.tokenizer import TOOLS_START, TOOLS_END

    tools = [{"name": "setLevel", "description": "Set a level.", "parameters": {"type": "object", "properties": {
        "roomName": {"type": "string"}, "when": {"type": "string", "format": "date"},
        "level": {"type": "integer", "minimum": 0, "maximum": 10}}, "required": ["roomName"]}}]
    example = {"system": "date: 2026-11-23 Mon 10:00", "tools": tools, "query": "den to 4",
               "answers": [{"name": "setLevel", "arguments": {"roomName": "den", "level": 4.0}}]}
    (head, turn), target, valid = render_example(example)
    shown = json.loads(head.split(TOOLS_START)[1].split(TOOLS_END)[0])
    assert valid
    assert shown[0]["name"] == "set_level"
    assert shown[0]["parameters"]["properties"]["when"]["description"] == "Date in YYYY-MM-DD format."
    assert shown[0]["parameters"]["properties"]["level"]["description"] == "Must be between 0 and 10."
    assert '[{"name":"set_level","arguments":{"room_name":"den","level":4}}]' in target
    assert turn.startswith("\nden to 4")


def test_the_prompt_prefix_is_tokenized_like_the_engine(tok):
    from cactus.agent import runtime
    from cactus.model.finetune import render_example
    from cactus.model.tokenizer import encode_pieces

    tools = [{"name": "getWeather", "description": "Weather for a city.", "parameters": {"type": "object",
              "properties": {"city": {"type": "string"}, "unit": {"enum": ["c", "f"]}}, "required": ["city"]}}]
    system = "date: 2026-11-23 Mon 10:00; locale: en-US"
    (head, _), _, _ = render_example({"system": system, "tools": tools, "query": "q", "answers": []})
    lib = runtime._lib(3)
    runtime._load_base(lib, 3)
    try:
        prefix = lib.cactus_init(system.encode(), json.dumps(tools, separators=(",", ":")).encode(), None)
    finally:
        runtime._active.pop(3, None)
    assert prefix == 1 + len(encode_pieces(tok, [head]))


def test_a_bad_line_names_its_line_number(tmp_path):
    from cactus.model.finetune import read_examples

    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"tools": [], "query": "a", "answers": []}) + "\n{not json\n")
    with pytest.raises(ValueError, match=r"data.jsonl:2: not a JSON object"):
        list(read_examples(str(path)))
    tool = {"name": "f", "parameters": {"type": "object", "properties": {}}}
    for row in ({"tools": {"oops": 1}, "query": "a", "answers": []}, {"tools": [tool], "query": None, "answers": []},
                {"messages": ["hi", "there"]}, {"tools": [tool], "query": "a", "answers": {"name": "f"}},
                {"messages": [{"role": "user", "content": "a"},
                              {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]}]}):
        path.write_text(json.dumps({"tools": [], "query": "a", "answers": []}) + "\n" + json.dumps(row) + "\n")
        with pytest.raises(ValueError, match=r"data.jsonl:2: "):
            list(read_examples(str(path)))


def test_held_out_calls_compare_by_value():
    from cactus.model.finetune import _calls_of
    from cactus.model.tokenizer import TOOL_CALL_START, TOOL_CALL_END

    def block(calls):
        return TOOL_CALL_START + json.dumps(calls) + TOOL_CALL_END

    one = block([{"name": "f", "arguments": {"level": 10, "on": True, "tags": ["a"]}}])
    assert _calls_of(one) == _calls_of(block([{"name": "f", "arguments": {"tags": ["a"], "on": True, "level": 10.0}}]))
    assert _calls_of(one) != _calls_of(block([{"name": "f", "arguments": {"level": 10, "on": 1, "tags": ["a"]}}]))
    assert _calls_of(block([{"name": "f"}])) == _calls_of(block([{"name": "f", "arguments": {}}]))
    assert _calls_of(block([{"name": "f", "arguments": {"data": []}}])) != _calls_of(
        block([{"name": "f", "arguments": {"data": {}}}]))
    assert _calls_of(block([{"name": "f", "arguments": {"n": 2**53}}])) != _calls_of(
        block([{"name": "f", "arguments": {"n": 2**53 + 1}}]))


@pytest.mark.parametrize("bad", [None, "stop", {}, {"name": 1}, {"name": ""},
                                 {"name": "stop", "arguments": None}, {"name": "stop", "arguments": []}])
def test_a_malformed_held_out_call_fails_the_whole_prediction(bad):
    from cactus.model.finetune import _calls_of
    from cactus.model.tokenizer import TOOL_CALL_START, TOOL_CALL_END

    stop = {"name": "stop", "arguments": {}}
    assert _calls_of(TOOL_CALL_START + json.dumps([bad]) + TOOL_CALL_END) is None
    assert _calls_of(TOOL_CALL_START + json.dumps([stop, bad]) + TOOL_CALL_END) is None


def test_held_out_calls_are_decoded_from_inside_the_reasoning_block(monkeypatch):
    from cactus.model import finetune, quantize, run
    from cactus.model.tokenizer import THINK_START, THINK_END, TOOL_CALL_START, TOOL_CALL_END

    call = TOOL_CALL_START + '[{"name":"f","arguments":{}}]' + TOOL_CALL_END
    prompts = []

    def generate(model, params, tokenizer, pieces, **options):
        prompts.append(pieces)
        return "derived\n" + THINK_END + "\n" + call

    monkeypatch.setattr(finetune, "render_example", lambda example: (("head", "turn"), call, True))
    monkeypatch.setattr(finetune, "merge_lora", lambda params, lora, scale: params)
    monkeypatch.setattr(quantize, "cq_ste_params", lambda params, bits: params)
    monkeypatch.setattr(run, "generate", generate)

    assert finetune._score_quantised(None, {}, {}, 1.0, None, [{"query": "q"}]) == (1, 1)
    assert prompts == [("head", "turn" + THINK_START + "\n")]


def test_examples_longer_than_the_window_are_skipped_not_cut(tok, tmp_path, capsys):
    from cactus.model.finetune import load_jsonl

    path = tmp_path / "data.jsonl"
    with open(path, "w") as handle:
        handle.write(json.dumps({"tools": [], "query": "short", "answers": []}) + "\n")
        handle.write(json.dumps({"tools": [], "query": "long " * 200, "answers": []}) + "\n")
    seqs, _, _ = load_jsonl(str(path), tok, max_len=64)
    assert seqs.shape == (1, 64)
    assert "skipped 1 example(s) longer than 64 tokens" in capsys.readouterr().out
