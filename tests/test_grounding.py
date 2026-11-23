from cactus.agent import grounding, runtime
import datetime
import json
from typing import List, Set

import pydantic
import pytest


class _Stub:
    def __init__(self):
        self.envelopes = []
        self.calls = []

    def cactus_init(self, system, tools, index):
        self.calls.append("init")
        return 0

    def cactus_load(self, blob, size):
        return 0

    def cactus_complete(self, text, *args):
        self.calls.append(("complete", text.decode("utf-8")))
        buffer = args[-2]
        envelope = self.envelopes.pop(0) if len(self.envelopes) > 1 else self.envelopes[0]
        buffer.value = json.dumps(envelope).encode("utf-8")
        return 0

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
    total: float = 0.0


class LineItem(pydantic.BaseModel):
    price: float


class Order(pydantic.BaseModel):
    items: List[LineItem]


def set_thermostat(temperature: int, mode: str = "auto"):
    """Set the thermostat.

    Args:
        temperature: target temperature in Celsius
        mode: heating strategy to use
    """
    return {"temperature": temperature, "mode": mode}


def _invoice(total, due_date="2026-09-01"):
    return {"vendor": "Acme Corp", "total": total, "due_date": due_date}


def _envelope(arguments, name, ungrounded):
    return {"type": "call", "confidence": 0.9,
            "function_calls": [{"name": name, "arguments": arguments}],
            "validation": {"ungrounded": list(ungrounded), "negation": False}}


def _extract_envelope(arguments, ungrounded=("Invoice.total",), name="Invoice"):
    return _envelope(arguments, name, ungrounded)


def _run_envelope(arguments, ungrounded=("set_thermostat.temperature",)):
    return _envelope(arguments, "set_thermostat", ungrounded)


def _call(due_date, name="Invoice"):
    return {"type": "call", "confidence": 0.9,
            "function_calls": [{"name": name,
                                "arguments": {"vendor": "Acme", "due_date": due_date}}]}


def test_complete_flags_call_dates_that_contradict_the_input(stub):
    import cactus

    stub.envelopes = [_call("2026-09-05")]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.complete("Send an invoice to Acme due on 5th September 2031")

    assert response["validation"]["ungrounded"] == ["Invoice.due_date"]


def test_complete_leaves_grounded_dates_alone(stub):
    import cactus

    stub.envelopes = [_call("2031-09-05")]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.complete("Send an invoice to Acme due on 5th September 2031")

    assert "validation" not in response


def test_input_without_a_year_is_not_checked(stub):
    import cactus

    stub.envelopes = [_call("2026-09-05")]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.complete("Send Acme an invoice due next Friday")

    assert "validation" not in response


def test_a_slash_date_does_not_mint_a_year_from_its_day_or_month(stub):
    import cactus

    stub.envelopes = [_call("2024-05-06")]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.complete("Send an invoice to Acme due on 5/6/24")

    assert "validation" not in response
    assert grounding._source_years("due on 5/6/24") == set()
    assert grounding._source_years("due on 2024-05-06") == {2024}


def test_extract_accepts_a_date_written_with_slashes(stub):
    import cactus

    stub.envelopes = [_call("2024-12-31")]
    invoice = cactus.extract("Invoice from Acme Corp due 12/31/24", Invoice)

    assert invoice.due_date == datetime.date(2024, 12, 31)


def test_extract_reuses_its_agent_across_calls(stub):
    import cactus

    stub.envelopes = [_call("2024-12-31")]
    cactus.extract("Invoice from Acme Corp due 12/31/24", Invoice)
    cactus.extract("Invoice from Acme Corp due 12/31/24", Invoice)

    assert [call for call in stub.calls if call in ("init", "reset")] == ["init", "reset", "reset"]


def test_extract_licenses_a_relative_date_against_its_date_fact(stub):
    import cactus

    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    text = "Invoice from Acme for the March 2019 order, due tomorrow"
    stub.envelopes = [_call(tomorrow.isoformat())]
    assert "validation" not in cactus.Needle(tools=[Invoice]).complete(text)

    invoice = cactus.extract(text, Invoice)

    assert invoice.due_date == tomorrow


def test_run_refuses_ungrounded_calls_unless_strict_is_off(stub):
    import cactus

    stub.envelopes = [_call("2026-09-05"), {"type": "respond", "function_calls": []}]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.run("Send an invoice to Acme due on 5th September 2031")
    assert response["results"] == [{"error": "ungrounded due_date"}]

    stub.envelopes = [_call("2026-09-05"), {"type": "respond", "function_calls": []}]
    agent.reset()
    response = agent.run("Send an invoice to Acme due on 5th September 2031", strict=False)
    assert response["results"][0].due_date == datetime.date(2026, 9, 5)


def test_system_facts_license_relative_dates(stub):
    import cactus

    stub.envelopes = [_call("2026-07-22")]
    agent = cactus.Needle(tools=[Invoice], system="date: 2026-07-21 Tue 14:30")
    response = agent.complete("invoice Acme tomorrow for the 2019 reunion")

    assert "validation" not in response


def test_a_key_ending_in_date_does_not_suppress_the_date_fact(stub):
    import cactus

    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    stub.envelopes = [_call(tomorrow.isoformat())]
    agent = cactus.Needle(tools=[Invoice], system="user: Sam; last update: never")
    response = agent.complete("invoice Acme tomorrow for the March 2019 order")

    assert "validation" not in response
    assert agent._system_text.startswith("date: ")
    assert grounding._with_date_fact("candidate: Sam").startswith("date: ")
    for system in ("date: 2026-07-21 Tue 14:30", "locale: en-US; date: Tue"):
        assert grounding._with_date_fact(system) == system


def test_years_carry_across_turns_until_reset(stub):
    import cactus

    stub.envelopes = [_call("2031-09-05")]
    agent = cactus.Needle(tools=[Invoice])
    assert "validation" not in agent.complete("bill Acme on 5th September 2031")
    assert "validation" not in agent.complete(json.dumps({"id": 42, "since": "2019-03-01"}))

    agent.reset()
    response = agent.complete("customer since March 2019, bill them")
    assert response["validation"]["ungrounded"] == ["Invoice.due_date"]


def test_engine_reported_fabrications_are_kept_and_block_execution(stub):
    import cactus

    envelope = _call("2031-09-05")
    envelope["validation"] = {"ungrounded": ["Invoice.vendor"]}
    stub.envelopes = [envelope, {"type": "respond", "function_calls": []}]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.run("bill someone on 5th September 2031")

    assert response["results"] == [{"error": "ungrounded vendor"}]
    assert stub.calls[-1] == ("complete", json.dumps([{"error": "ungrounded vendor"}]))


def test_extract_clears_a_thousands_separated_number(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(1200.0))]
    invoice = cactus.extract("Invoice from Acme Corp, $1,200.00, due 2026-09-01", Invoice)

    assert invoice.total == 1200.0
    assert invoice.due_date == datetime.date(2026, 9, 1)


def test_extract_clears_a_thousands_separated_integer(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(1200))]
    invoice = cactus.extract("Invoice from Acme Corp, $1,200, due 2026-09-01", Invoice)

    assert invoice.total == 1200


def test_extract_leaves_an_unseparated_number_working(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(1200.0))]
    invoice = cactus.extract("Invoice from Acme Corp, $1200.00, due 2026-09-01", Invoice)

    assert invoice.total == 1200.0


def test_extract_still_rejects_a_fabricated_number(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(9999.0))]
    with pytest.raises(grounding.ExtractionValidationError) as excinfo:
        cactus.extract("Invoice from Acme Corp, $1,200.00, due 2026-09-01", Invoice)

    assert "total" in str(excinfo.value)


def test_extract_still_rejects_a_non_numeric_engine_flag(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(1200.0),
                                        ungrounded=("Invoice.vendor",))]
    with pytest.raises(grounding.ExtractionValidationError) as excinfo:
        cactus.extract("Invoice from Acme Corp, $1,200.00, due 2026-09-01", Invoice)

    assert "vendor" in str(excinfo.value)


def test_extract_clears_a_nested_separated_number(stub):
    import cactus

    stub.envelopes = [_extract_envelope({"items": [{"price": 1100.0}]},
                                        ungrounded=("Order.items[0].price",),
                                        name="Order")]
    order = cactus.extract("Order with one item priced $1,100.00", Order)

    assert order.items[0].price == 1100.0


def test_extract_does_not_clear_a_digit_run_inside_a_longer_number(stub):
    import cactus

    for source in ("Invoice from Acme Corp, $12,000.00, due 2026-09-01",
                   "Invoice from Acme Corp, $11,200.00, due 2026-09-01",
                   "Invoice from Acme Corp, $1,2000.00, due 2026-09-01"):
        stub.envelopes = [_extract_envelope(_invoice(1200.0))]
        with pytest.raises(grounding.ExtractionValidationError):
            cactus.extract(source, Invoice)


def test_extract_does_not_clear_a_number_absent_from_the_source(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(1200.0))]
    with pytest.raises(grounding.ExtractionValidationError):
        cactus.extract("Invoice from Acme Corp, due 2026-09-01", Invoice)


def test_extract_does_not_read_a_date_hyphen_as_a_minus_sign(stub):
    import cactus

    for value in (-9.0, -1.0):
        stub.envelopes = [_extract_envelope(_invoice(value))]
        with pytest.raises(grounding.ExtractionValidationError):
            cactus.extract("Invoice from Acme Corp, $1,200.00, due 2026-09-01",
                           Invoice)


def test_extract_does_not_read_a_range_hyphen_as_a_minus_sign(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(-1400.0))]
    with pytest.raises(grounding.ExtractionValidationError):
        cactus.extract("Invoice from Acme Corp, $1,200.00-1,400.00, due 2026-09-01",
                       Invoice)


def test_extract_clears_a_written_negative(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(-1200.0))]
    invoice = cactus.extract("Invoice from Acme Corp, -1,200.00, due 2026-09-01",
                             Invoice)

    assert invoice.total == -1200.0


def test_extract_clears_a_zero_against_its_source(stub):
    import cactus

    stub.envelopes = [_extract_envelope(_invoice(0.0))]
    invoice = cactus.extract("Invoice from Acme Corp, $0.00, due 2026-09-01", Invoice)

    assert invoice.total == 0.0


def test_run_executes_a_grounded_number_and_refuses_an_ungrounded_sibling(stub):
    import cactus

    envelope = {"type": "call", "confidence": 0.9,
                "function_calls": [
                    {"name": "set_thermostat", "arguments": {"temperature": 21}},
                    {"name": "set_thermostat", "arguments": {"temperature": 22}}],
                "validation": {"ungrounded": ["set_thermostat.temperature"],
                               "negation": False}}
    stub.envelopes = [envelope, {"type": "respond", "function_calls": []}]
    agent = cactus.Needle(tools=[set_thermostat])
    response = agent.run("make it 21 and cool the room")

    assert response["results"] == [{"temperature": 21, "mode": "auto"},
                                   {"error": "ungrounded temperature"}]


def test_run_executes_a_separated_number_grounded_in_the_query(stub):
    import cactus

    stub.envelopes = [_run_envelope({"temperature": 1200}),
                      {"type": "respond", "function_calls": []}]
    agent = cactus.Needle(tools=[set_thermostat])
    response = agent.run("set it to 1,200")

    assert response["results"] == [{"temperature": 1200, "mode": "auto"}]


def test_run_refuses_a_number_absent_from_the_query(stub):
    import cactus

    stub.envelopes = [_run_envelope({"temperature": 99}),
                      {"type": "respond", "function_calls": []}]
    agent = cactus.Needle(tools=[set_thermostat])
    response = agent.run("make it 21 and cool the room")

    assert response["results"] == [{"error": "ungrounded temperature"}]


def test_run_still_refuses_a_non_numeric_engine_flag(stub):
    import cactus

    stub.envelopes = [_run_envelope({"temperature": 21},
                                    ungrounded=("set_thermostat.mode",)),
                      {"type": "respond", "function_calls": []}]
    agent = cactus.Needle(tools=[set_thermostat])
    response = agent.run("make it 21 and cool the room")

    assert response["results"] == [{"error": "ungrounded mode"}]


def test_a_time_after_a_day_and_month_is_not_read_as_a_year(stub):
    import cactus

    stub.envelopes = [_call("2026-06-05")]
    agent = cactus.Needle(tools=[Invoice])
    response = agent.complete("Send an invoice to Acme due on 5 June 19:30")

    assert "validation" not in response
    assert grounding._source_years("due on 5 June 19:30") == set()
    assert grounding._source_years("due on June 5 7 pm") == set()
    assert grounding._source_years("due on June 5, 2031 19:30") == {2031}
    assert grounding._source_years("due on 5 June 2031") == {2031}


def test_extract_accepts_a_date_followed_by_a_time(stub):
    import cactus

    stub.envelopes = [_call("2026-03-03")]
    invoice = cactus.extract("Invoice from Acme Corp due March 3 14:00", Invoice)

    assert invoice.due_date == datetime.date(2026, 3, 3)


@pytest.mark.parametrize(("text", "expected"), [
    ("due Dec. 25, 2026", {2026}),
    ("due 25 Dec. 2026", {2026}),
    ("due Sept. 12, 2025", {2025}),
    ("due 12 Sept. 2025", {2025}),
    ("due Sep. 2025", {2025}),
])
def test_an_abbreviated_month_with_a_period_still_gives_its_year(text, expected):
    assert grounding._source_years(text) == expected


def test_extract_accepts_dates_written_with_abbreviated_months_and_periods(stub):
    import cactus

    stub.envelopes = [_call("2026-12-25")]
    invoice = cactus.extract("Invoice from Acme, issued Jun 5, 2025 and due Dec. 25, 2026", Invoice)

    assert invoice.due_date == datetime.date(2026, 12, 25)


class Shipment(pydantic.BaseModel):
    invoice: Invoice


def ship(shipment: Shipment):
    "Ship an order with its invoice."


def test_complete_checks_dates_inside_a_nested_model_argument(stub):
    import cactus

    stub.envelopes = [{"type": "call", "confidence": 0.9, "function_calls": [{
        "name": "ship",
        "arguments": {"shipment": {"invoice": {"vendor": "Acme", "due_date": "2026-09-05"}}},
    }]}]
    agent = cactus.Needle(tools=[ship])
    response = agent.complete("Ship the Acme order, invoice due on 5th September 2031")

    assert response["validation"]["ungrounded"] == ["ship.shipment.invoice.due_date"]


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
                      {"type": "respond", "function_calls": []}]
    response = cactus.Needle(tools=[tag]).run("tag it b and a at level 3")

    assert received == [({"a", "b"}, 3)]
    fed_back = json.loads(stub.calls[-1][1])
    assert sorted(fed_back[0]["tags"]) == ["a", "b"] and fed_back[0]["level"] == 3
    assert fed_back[1] == {"error": "level: Input should be a valid integer, unable to parse string as an integer"}
    assert response["results"][1] == fed_back[1]
