from cactus.agent import runtime
import pytest


class _Agent:
    def __init__(self, tools, weights):
        self.tools = tools
        self.weights = weights
        self.calls = []

    def complete(self, query, max_new_tokens=256):
        self.calls.append(("complete", query))
        return {"type": "text", "text": query}

    def reset(self):
        self.calls.append("reset")

    def close(self):
        self.calls.append("close")


@pytest.fixture
def agents(monkeypatch):
    """Stand in for Needle, and fail the test if the global engine is touched."""
    import cactus

    made = []

    def build(tools=None, weights=None, **_kwargs):
        agent = _Agent(tools, weights)
        made.append(agent)
        return agent

    def refuse(*_args, **_kwargs):
        raise AssertionError("the playground reached the process-global engine")

    monkeypatch.setattr(cactus, "Needle", build)
    monkeypatch.setattr(runtime, "_lib", refuse)
    return made


def test_a_second_query_on_the_same_tools_rewinds_that_agent(agents):
    from cactus.playground.server import Engine

    engine = Engine()
    engine.complete("[]", "one")
    engine.complete("[]", "two")

    assert len(agents) == 1
    assert agents[0].calls == [("complete", "one"), "reset", ("complete", "two")]


def test_new_tools_build_a_fresh_agent_without_rewinding(agents):
    from cactus.playground.server import Engine

    engine = Engine()
    engine.complete("[]", "one")
    engine.complete('[{"name": "t"}]', "two")

    assert len(agents) == 2
    assert "reset" not in agents[0].calls
    assert agents[1].calls == [("complete", "two")]


def test_reset_closes_the_agent_it_drops(agents):
    from cactus.playground.server import Engine

    engine = Engine()
    engine.complete("[]", "one")
    engine.reset()

    assert agents[0].calls[-1] == "close"
    assert engine.agent is None
    assert engine.tools_json is None


def test_a_tuned_agent_is_rewound_through_itself(agents):
    from cactus.playground.server import Engine

    engine = Engine(weights="tuned.cact")
    engine.complete("[]", "one")
    engine.complete("[]", "two")

    assert agents[0].weights == "tuned.cact"
    assert "reset" in agents[0].calls


def test_replacing_tools_closes_the_previous_agent_and_keeps_it_on_failure(agents, monkeypatch):
    import cactus
    from cactus.playground.server import Engine

    engine = Engine(weights="tuned.cact")
    engine.complete("[]", "one")
    engine.complete('[{"name": "t"}]', "two")

    assert agents[0].calls[-1] == "close"
    assert engine.agent is agents[1]

    real_build = cactus.Needle

    def fail_on_bad(tools=None, weights=None, **kwargs):
        if tools == "bad":
            raise RuntimeError("invalid tools")
        return real_build(tools=tools, weights=weights, **kwargs)

    monkeypatch.setattr(cactus, "Needle", fail_on_bad)
    with pytest.raises(RuntimeError, match="invalid tools"):
        engine.complete("bad", "three")

    assert "close" not in agents[1].calls
    assert engine.agent is agents[1]
    assert engine.tools_json == '[{"name": "t"}]'


def test_load_weights_closes_the_previous_agent_and_keeps_it_on_failure(agents, monkeypatch):
    import cactus
    from cactus.playground.server import Engine

    engine = Engine(weights="first.cact")
    engine.load()
    engine.load_weights("second.cact")

    assert agents[0].calls[-1] == "close"
    assert engine.agent is agents[1]
    assert engine.weights == "second.cact"
    assert engine.name == "second.cact"
    assert engine.tools_json == "[]"

    real_build = cactus.Needle

    def fail_on_corrupt(tools=None, weights=None, **kwargs):
        if weights == "corrupt.cact":
            raise RuntimeError("bad weights")
        return real_build(tools=tools, weights=weights, **kwargs)

    monkeypatch.setattr(cactus, "Needle", fail_on_corrupt)
    with pytest.raises(RuntimeError, match="bad weights"):
        engine.load_weights("corrupt.cact")

    assert "close" not in agents[1].calls
    assert engine.agent is agents[1]
    assert engine.weights == "second.cact"
    assert engine.name == "second.cact"


def test_finetune_worker_marks_failed_on_system_exit(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from cactus.playground import server

    ft_state = {"running": False, "step": "", "log": [], "checkpoint": None, "error": None}
    monkeypatch.setattr(server, "_FT", ft_state)
    monkeypatch.setattr(server, "_DOWNLOADS", tmp_path)

    build_mod = ModuleType("cactus.model.build")
    build_mod.build_main = lambda args: None
    finetune_mod = ModuleType("cactus.model.finetune")
    finetune_mod.DEFAULT_BASE = "base.safetensors"

    def fail_no_examples(args, progress=None):
        raise SystemExit("no usable examples fit in --max-len 1024 tokens")

    finetune_mod.finetune_local = fail_no_examples
    generate_mod = ModuleType("cactus.model.generate")

    def generate_dataset(tools, samples, *, api_key, progress, provider, model):
        assert (provider, model, api_key) == ("xindu", "gemini-4-argon", "test-key")
        return [{"messages": []}]

    generate_mod.generate_dataset = generate_dataset

    monkeypatch.setitem(sys.modules, "cactus.model.build", build_mod)
    monkeypatch.setitem(sys.modules, "cactus.model.finetune", finetune_mod)
    monkeypatch.setitem(sys.modules, "cactus.model.generate", generate_mod)

    server._finetune_worker("[]", "test-key", 1, engine=None,
                            provider="xindu", model="gemini-4-argon")

    assert ft_state["running"] is False
    assert ft_state["step"] == "failed"
    assert ft_state["error"] == "no usable examples fit in --max-len 1024 tokens"
    assert ft_state["log"][-1] == "no usable examples fit in --max-len 1024 tokens"
