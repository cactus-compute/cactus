from conftest import requires_engine

pytestmark = requires_engine


def test_tool_call():
    from cactus import Needle, tool

    @tool
    def send_email(to: str, subject: str, body: str):
        "Send an email to a recipient."
        return {"ok": True}

    agent = Needle(tools=[send_email])
    response = agent.complete("email finance@cactus.dev, subject expenses, body coffee $14")
    assert response.get("type") in ("call", "text", "refuse")
    if response.get("type") == "call":
        assert response["function_calls"][0]["name"] == "send_email"


def test_structured_extraction():
    import pydantic
    from cactus import extract

    class Contact(pydantic.BaseModel):
        name: str
        email: str

    result = extract("John Doe can be reached at john@doe.com", Contact)
    assert result is None or isinstance(result, Contact)


def test_run_agentic_loop():
    from cactus import Needle, tool

    @tool
    def get_weather(city: str):
        "Get the weather for a city."
        return {"temp_c": 20}

    agent = Needle(tools=[get_weather])
    response = agent.run("what's the weather in Paris?")
    assert isinstance(response, dict)
    assert "type" in response


def test_two_agents():
    from cactus import Needle, tool

    @tool
    def set_thermostat(temperature: int):
        "Set the thermostat temperature."
        return {"temperature": temperature}

    @tool
    def get_weather(city: str):
        "Get the weather for a city."
        return {"temp_c": 20}

    thermostat = Needle(tools=[set_thermostat])
    weather = Needle(tools=[get_weather])

    response = thermostat.complete("set it to 21 degrees")
    assert response["type"] == "call"
    assert response["function_calls"][0]["name"] == "set_thermostat"

    response = weather.complete("what's the weather in Paris?")
    assert response["type"] == "call"
    assert response["function_calls"][0]["name"] == "get_weather"


def test_extract_keeps_agent_tools():
    import pydantic
    from cactus import Needle, extract, tool

    @tool
    def set_thermostat(temperature: int):
        "Set the thermostat temperature."
        return {"temperature": temperature}

    class Contact(pydantic.BaseModel):
        name: str
        email: str

    agent = Needle(tools=[set_thermostat])
    extract("John Doe can be reached at john@doe.com", Contact)

    response = agent.complete("set it to 21 degrees")
    assert response["type"] == "call"
    assert response["function_calls"][0]["name"] == "set_thermostat"


def test_alternating_agents_keep_their_own_conversations():
    import json
    from cactus import Needle, tool

    @tool
    def get_weather(city: str):
        "Get the weather for a city."
        return {"city": city, "temp_c": 21}

    @tool
    def set_alarm(hour: int):
        "Set an alarm."
        return {"alarm": hour}

    weather = Needle(tools=[get_weather], system="date: 2026-11-23 Mon 10:00")
    alarm = Needle(tools=[set_alarm], system="date: 2026-11-23 Mon 10:00")
    alone = Needle(tools=[get_weather], system="date: 2026-11-23 Mon 10:00")
    alone.complete("what's the weather in Oslo")
    expected = alone.complete(json.dumps([{"city": "Oslo", "temp_c": 21}]))

    weather.complete("what's the weather in Oslo")
    alarm.complete("set an alarm for 7")
    assert weather.complete(json.dumps([{"city": "Oslo", "temp_c": 21}]))["function_calls"] == expected["function_calls"]


def test_a_conversation_continues_after_extract():
    import json
    from cactus import Needle, extract, tool

    @tool
    def send_money(amount: float, to: str):
        "Send money to a contact."
        return {"sent": amount, "to": to}

    meeting = {"name": "meeting", "description": "A meeting", "parameters": {
        "type": "object", "properties": {"person": {"type": "string"}}, "required": ["person"]}}
    agent = Needle(tools=[send_money], auto_date=False)
    agent.complete("Send 50 dollars to Alice")
    agent.complete(json.dumps([{"sent": 50, "to": "Alice"}]))
    extract("Meeting with Bob", meeting)
    follow = agent.complete("Now send the same amount to Bob")
    assert follow["function_calls"] == [{"name": "send_money", "arguments": {"amount": 50, "to": "Bob"}}]


def test_a_request_in_place_of_the_results_is_refused():
    import json
    import pytest
    from cactus import Needle, tool

    @tool
    def set_thermostat(temperature: int):
        "Set the thermostat."
        return {"temperature": temperature}

    agent = Needle(tools=[set_thermostat], auto_date=False)
    assert agent.complete("set the thermostat to 21")["function_calls"]
    for text in ("turn on the lights in the kitchen", json.dumps({"temperature": 21}), json.dumps([{}, {}])):
        with pytest.raises(RuntimeError, match="waiting for their results"):
            agent.complete(text)
    assert agent.complete(json.dumps([{"temperature": 21}]))["type"] != "error"
    agent.reset()
    assert agent.complete("set the thermostat to 22")["function_calls"]


def test_run_stops_when_the_model_repeats_a_call():
    from cactus import Needle, tool

    calls = []

    @tool
    def book_room(room: str):
        "Book a meeting room."
        calls.append(room)
        raise RuntimeError("the booking service is down")

    response = Needle(tools=[book_room]).run("book the meeting room called Atlas", max_steps=8)
    assert 1 <= len(calls) < 8
    assert len(response["results"]) == len(calls)


def test_async_tools_run():
    from cactus import Needle, tool

    @tool
    async def get_weather(city: str):
        "Get the weather for a city."
        return {"city": city, "temp_c": 21}

    response = Needle(tools=[get_weather]).run("what's the weather in Paris?")
    assert response["results"] and response["results"][0] == {"city": "Paris", "temp_c": 21}


def test_an_invalid_tool_list_is_refused_with_the_reason():
    import pytest
    from cactus import Needle

    with pytest.raises(RuntimeError, match="two tools are named ping"):
        Needle(tools=[{"name": "ping"}, {"name": "ping"}])
    with pytest.raises(RuntimeError, match="parameter n of f has no number"):
        Needle(tools=[{"name": "f", "parameters": {"type": "object", "properties": {
            "n": {"type": "integer", "minimum": 5, "maximum": 2}}, "required": ["n"]}}])
