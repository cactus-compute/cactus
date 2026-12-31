from cactus.agent import grounding, runtime
import asyncio
import datetime
import json
from typing import Set

import pydantic
import pytest


class _Stub:
    def __init__(self):
        self.envelopes = []
        self.calls = []

    def cactus_init(self, system, tools, index):
        self.calls.append(("init", system.decode("utf-8")))
        return 0

    def cactus_load(self, blob, size):
        return 0

    def _answer(self, kind, text, buffer):
        self.calls.append((kind, text.decode("utf-8")))
        envelope = self.envelopes.pop(0) if len(self.envelopes) > 1 else self.envelopes[0]
        buffer.value = json.dumps(envelope).encode("utf-8")
        return 0

    def cactus_complete(self, text, *args):
        return self._answer("complete", text, args[-2])

    def cactus_reset(self):
        self.calls.append("reset")


@pytest.fixture
def stub(monkeypatch, tmp_path):
    engine = _Stub()
    base = tmp_path / "needle3.cact"
    base.write_bytes((0x05E12A84).to_bytes(4, "little") + b"base weights")
    monkeypatch.setattr(runtime, "_lib", lambda generation=3: engine)
    monkeypatch.setattr(runtime, "_library_path", lambda generation=3: "/tmp/libneedle3")
    monkeypatch.setattr(runtime, "_base_weights_path", lambda generation: str(base))
    monkeypatch.setattr(runtime, "_active", {})
    monkeypatch.setattr(runtime, "_loaded_base", {})
    monkeypatch.setattr("cactus.agent.text._shared", {})
    return engine


class Invoice(pydantic.BaseModel):
    vendor: str
    due_date: datetime.date


def _call(name, arguments, ungrounded=()):
    envelope = {"type": "call", "confidence": 0.9, "function_calls": [{"name": name, "arguments": arguments}]}
    envelope["validation"] = {"ungrounded": list(ungrounded)}
    return envelope


_DONE = {"type": "respond", "function_calls": []}


def test_extract_returns_the_record_and_reuses_its_agent(stub):
    import cactus

    stub.envelopes = [_call("Invoice", {"vendor": "Acme", "due_date": "2024-12-31"})]
    invoice = cactus.extract("Invoice from Acme due 12/31/24", Invoice)
    cactus.extract("Invoice from Acme due 12/31/24", Invoice)

    assert invoice == Invoice(vendor="Acme", due_date=datetime.date(2024, 12, 31))
    assert [c if c == "reset" else c[0] for c in stub.calls if c == "reset" or c[0] == "init"] == ["init", "reset", "reset"]


def test_agent_extract_keeps_auto_date_off(stub):
    import cactus

    stub.envelopes = [_call("Invoice", {"vendor": "Acme", "due_date": "2024-12-31"})]
    for auto_date in (True, False):
        agent = cactus.Needle(tools="[]", system="currency: INR", auto_date=auto_date)
        agent.extract("Invoice from Acme due 12/31/24", Invoice)

    assert [c[1] for c in stub.calls if c != "reset" and c[0] == "init"][-1] == "currency: INR"


def test_extract_refuses_a_string_the_input_never_states_unless_strict_is_off(stub):
    import cactus

    stub.envelopes = [_call("Invoice", {"vendor": "Globex", "due_date": "2024-12-31"}, ["Invoice.vendor"])]
    with pytest.raises(cactus.ExtractionValidationError, match="vendor"):
        cactus.extract("Invoice due 12/31/24", Invoice)
    assert cactus.extract("Invoice due 12/31/24", Invoice, strict=False).vendor == "Globex"


def test_extract_refuses_a_negated_request(stub):
    import cactus

    envelope = _call("Invoice", {"vendor": "Acme", "due_date": "2024-12-31"})
    envelope["validation"]["negation"] = True
    stub.envelopes = [envelope]
    with pytest.raises(cactus.ExtractionValidationError, match="negated request"):
        cactus.extract("don't invoice Acme", Invoice)


def test_run_refuses_ungrounded_calls_unless_strict_is_off(stub):
    import cactus

    stub.envelopes = [_call("Invoice", {"vendor": "Globex", "due_date": "2031-09-05"}, ["Invoice.vendor"]), _DONE]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.run("bill someone on 5th September 2031")

    assert response["results"] == [{"error": "ungrounded vendor"}]
    assert stub.calls[-1] == ("complete", json.dumps([{"error": "ungrounded vendor"}]))

    stub.envelopes = [_call("Invoice", {"vendor": "Globex", "due_date": "2031-09-05"}, ["Invoice.vendor"]), _DONE]
    agent.reset()
    response = agent.run("bill someone on 5th September 2031", strict=False)
    assert response["results"][0].vendor == "Globex"


def test_run_reports_why_it_stopped(stub):
    import cactus

    def ping(host: str):
        """Ping a host."""
        return "pong"

    agent = cactus.Needle(tools=[ping], stateless=True)
    stub.envelopes = [_call("ping", {"host": "a"}), _DONE]
    assert agent.run("ping a")["stop_reason"] == "done"
    stub.envelopes = [_call("ping", {"host": "a"})]
    assert agent.run("ping a")["stop_reason"] == "repeated"
    stub.envelopes = [_call("ping", {"host": "a"}), _call("ping", {"host": "b"}), _call("ping", {"host": "c"})]
    response = agent.run("ping them", max_steps=2)
    assert response["stop_reason"] == "max_steps" and response["function_calls"] == [{"name": "ping", "arguments": {"host": "c"}}]
    stub.envelopes = [_call("ping", {"host": "a"}), _DONE]
    assert agent.run("ping a", max_steps=1)["stop_reason"] == "done"
    stub.envelopes = [{"type": "respond", "success": False, "error_code": "truncated", "function_calls": []}]
    assert agent.run("ping a")["stop_reason"] == "truncated"


def test_a_run_and_an_extraction_each_send_one_event(stub, monkeypatch):
    import cactus

    events = []
    monkeypatch.setattr("cactus.agent.text._track", lambda name, props=None: events.append(name))

    def ping(host: str):
        """Ping a host."""
        return "pong"

    stub.envelopes = [_DONE]
    cactus.Needle(tools=[ping], stateless=True).run("ping a")
    stub.envelopes = [_call("Invoice", {"vendor": "Acme", "due_date": "2026-06-05"})]
    cactus.extract("Acme bills on 2026-06-05", Invoice)
    assert events == ["run", "extract"]


def test_ungrounded_paths_belong_to_the_longest_called_tool_name():
    response = {"function_calls": [{"name": "orders.create"}, {"name": "orders"}],
                "validation": {"ungrounded": ["orders.create.quantity", "orders.note", "orders.create"]}}
    assert grounding._ungrounded_paths(response) == {"orders.create": {"quantity", "orders.create"}, "orders": {"note"}}


def test_async_tools_of_one_run_share_one_event_loop(stub):
    import cactus

    loops = []

    async def fetch(url: str):
        """Fetch a page."""
        loops.append(asyncio.get_running_loop())
        return "ok"

    stub.envelopes = [_call("fetch", {"url": "a"}), _call("fetch", {"url": "b"}), _DONE]
    response = cactus.Needle(tools=[fetch]).run("fetch a then b")

    assert response["results"] == ["ok", "ok"] and len(loops) == 2 and loops[0] is loops[1]


def test_run_works_inside_a_running_event_loop(stub):
    import cactus

    async def fetch(url: str):
        """Fetch a page."""
        return "ok"

    async def main():
        stub.envelopes = [_call("fetch", {"url": "a"}), _DONE]
        return cactus.Needle(tools=[fetch]).run("fetch a")

    assert asyncio.run(main())["results"] == ["ok"]


def test_an_agent_replays_its_conversation_after_another_agent_ran(stub):
    import cactus

    stub.envelopes = [_call("Invoice", {"vendor": "Acme", "due_date": "2031-09-05"}), _DONE]
    agent = cactus.Needle(tools=[Invoice], auto_date=False)
    agent.complete("bill Acme")
    agent.complete('[{"id": 42}]')
    cactus.Needle(tools=[Invoice], system="other", auto_date=False).complete("hi")
    agent.complete("and Globex")

    assert [c for c in stub.calls if c != "reset"][-4:] == [
        ("init", ""), ("complete", "bill Acme"), ("complete", '[{"id": 42}]'), ("complete", "and Globex")]


def test_a_reset_agent_replays_nothing(stub):
    import cactus

    stub.envelopes = [_DONE]
    agent = cactus.Needle(tools=[Invoice], auto_date=False)
    agent.complete("bill Acme")
    agent.reset()
    cactus.Needle(tools=[Invoice], system="other", auto_date=False).complete("hi")
    agent.complete("new query")

    assert [c for c in stub.calls if c != "reset"][-2:] == [("init", ""), ("complete", "new query")]


def test_the_date_fact_is_taken_when_a_conversation_starts(stub, monkeypatch):
    import cactus

    days = iter([datetime.datetime(2026, 11, 23, 10, 0), datetime.datetime(2026, 11, 24, 9, 0),
                 datetime.datetime(2026, 11, 24, 9, 0), datetime.datetime(2026, 11, 25, 8, 0)])

    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return next(days)

    monkeypatch.setattr(grounding.datetime, "datetime", Clock)
    stub.envelopes = [_DONE]
    agent = cactus.Needle(tools=[Invoice])
    agent.complete("hi")
    agent.complete("again")
    agent.reset()
    agent.complete("new day")

    inits = [c[1] for c in stub.calls if c != "reset" and c[0] == "init"]
    assert inits == ["date: 2026-11-23 Mon 10:00", "date: 2026-11-24 Tue 09:00", "date: 2026-11-25 Wed 08:00"]


def test_the_date_fact_is_added_unless_the_system_prompt_has_one():
    assert grounding._with_date_fact("candidate: Sam").startswith("date: ")
    assert grounding._with_date_fact("").startswith("date: ")
    for system in ("date: 2026-07-21 Tue 14:30", "locale: en-US; date: Tue", "due 2026-07-21", '{"Date": "Tue"}', "{not json"):
        assert grounding._with_date_fact(system) == system
    facts = json.loads(grounding._with_date_fact('{"locale": "en-US"}'))
    assert list(facts) == ["date", "locale"] and facts["locale"] == "en-US"


def test_run_validates_arguments_and_returns_invalid_calls_to_the_model(stub):
    import cactus

    received = []

    @cactus.tool
    def tag(tags: Set[str], level: int):
        """Tag a note."""
        received.append((tags, level))
        return {"tags": tags, "level": level}

    stub.envelopes = [{"type": "call", "confidence": 0.9, "function_calls": [
                          {"name": "tag", "arguments": {"tags": ["b", "a", "b"], "level": "3"}},
                          {"name": "tag", "arguments": {"tags": [], "level": "high"}}]},
                      _DONE]
    response = cactus.Needle(tools=[tag]).run("tag it b and a at level 3")

    assert received == [({"a", "b"}, 3)]
    fed_back = json.loads(stub.calls[-1][1])
    assert sorted(fed_back[0]["tags"]) == ["a", "b"] and fed_back[0]["level"] == 3
    assert fed_back[1] == {"error": "level: Input should be a valid integer, unable to parse string as an integer"}
    assert response["results"][1] == fed_back[1]


def test_a_decorated_method_takes_its_arguments_without_self(stub):
    import cactus

    class Lights:
        def __init__(self):
            self.rooms = []

        @cactus.tool(triggers=[r"\blights?\b"])
        def switch(self, room: str):
            """Switch the lights.

            Args:
                room: Which room.
            """
            self.rooms.append(room)
            return "ok"

    lights = Lights()
    agent = cactus.Needle(tools=[lights.switch])
    tools = json.loads(agent._tools_json)
    assert tools[0]["parameters"]["required"] == ["room"] and tools[0]["triggers"] == [r"\blights?\b"]
    stub.envelopes = [_call("switch", {"room": "den"}), _DONE]
    agent.run("lights in the den")
    assert lights.rooms == ["den"]
