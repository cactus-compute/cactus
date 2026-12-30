"""Held-out call comparisons do not require an engine or a checkpoint."""

import json

import pytest

pytest.importorskip("sentencepiece")

from cactus.model.finetune import _calls_of
from cactus.model.tokenizer import TOOL_CALL_END, TOOL_CALL_START


def block(calls):
    return TOOL_CALL_START + json.dumps(calls) + TOOL_CALL_END


CALL = {"name": "stop", "arguments": {}}


@pytest.mark.parametrize("bad", [None, "stop", {}, {"name": 1}, {"name": ""},
                                  {"name": "stop", "arguments": []},
                                  {"name": "stop", "arguments": False}])
def test_invalid_call_invalidates_the_whole_prediction(bad):
    # Dropping a bad entry would credit a refusal or a correct prefix.
    assert _calls_of(block([bad])) is None
    assert _calls_of(block([CALL, bad])) is None


def test_truncated_call_block_is_not_an_exact_match():
    assert _calls_of(TOOL_CALL_START + json.dumps([CALL])) is None


def test_a_second_call_block_cannot_hide_behind_a_correct_first_one():
    assert _calls_of(block([CALL]) + block([CALL])) is None


def test_argument_comparison_preserves_json_types_and_integer_precision():
    def prediction(value):
        return _calls_of(block([{"name": "record", "arguments": {"data": value}}]))

    assert prediction([]) != prediction({})
    assert prediction([{"x": 1, "y": 2}]) == prediction([{"y": 2, "x": 1.0}])
    assert prediction(True) != prediction(1)
    assert prediction(2**53) != prediction(2**53 + 1)


def test_no_call_and_no_argument_conventions_are_unchanged():
    assert _calls_of("no action") == _calls_of(block([])) == []
    assert _calls_of(block([{"name": "stop"}])) == _calls_of(block([CALL]))
