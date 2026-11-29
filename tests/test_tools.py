import datetime
import enum
import functools
import inspect
import sys
import typing

import pydantic
import pytest

from cactus import tool, Field
from cactus.agent.tools import build_schema, error_text, tool_spec

pep604 = pytest.mark.skipif(sys.version_info < (3, 10),
                            reason="PEP 604 unions need Python 3.10+")


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class Address(pydantic.BaseModel):
    city: str


class Customer(pydantic.BaseModel):
    "A customer."
    name: str
    address: Address


def _one_argument(annotation):
    def f(**kwargs):
        pass

    f.__signature__ = inspect.Signature([
        inspect.Parameter("value", inspect.Parameter.KEYWORD_ONLY, annotation=annotation)])
    f.__annotations__ = {"value": annotation}
    return f


@pytest.mark.parametrize("annotation", [
    str, int, float, bool, typing.Any, datetime.date, typing.Literal["fast", "slow"], typing.Literal[80, 443],
    Level, typing.List[int], typing.Set[str], typing.Tuple[str, int], typing.Tuple[float, ...], dict,
    typing.Dict[str, int], typing.Optional[int], typing.Union[int, str], Customer,
    typing.Optional[typing.List[Customer]],
    typing.Annotated[int, Field(ge=0, le=100, description="percent")],
    typing.Annotated[typing.List[str], Field(min_items=1, unique_items=True)],
    typing.Annotated[str, Field(pattern="^[a-z]+$", min_length=1, format="email")],
    typing.Annotated[str, Field(enum=["c", "f"], const="c")],
])
def test_parameters_are_pydantic_json_schema(annotation):
    f = _one_argument(annotation)
    assert build_schema(f)["parameters"] == pydantic.TypeAdapter(f).json_schema()


def test_defaults_and_field_defaults_follow_pydantic():
    def f(city: str, units: str = "metric", country: typing.Optional[str] = None,
          temp: int = Field(20, description="temperature", ge=0)):
        pass

    assert build_schema(f)["parameters"] == pydantic.TypeAdapter(f).json_schema()


@pep604
def test_pep604_unions_match_typing_unions():
    def f(value: int | str, name: str | None = None):
        pass

    def g(value: typing.Union[int, str], name: typing.Optional[str] = None):
        pass

    assert build_schema(f)["parameters"] == build_schema(g)["parameters"]


def test_docstring_args_describe_arguments_unless_a_field_does():
    def f(city: str, units: typing.Annotated[str, Field(description="metric or imperial")] = "metric"):
        """Look up weather.

        Args:
            city: the city to look up
            units: ignored because the field describes it
        """

    schema = build_schema(f)
    assert schema["name"] == "f"
    assert schema["description"] == "Look up weather."
    assert schema["parameters"]["properties"]["city"]["description"] == "the city to look up"
    assert schema["parameters"]["properties"]["units"]["description"] == "metric or imperial"


def test_docstring_arg_description_keeps_its_wrapped_lines():
    def f(time: str, label: str = ""):
        """Set an alarm.

        Args:
            time: The alarm time in 24-hour HH:MM form, for example 07:30
                or 18:45. Never a relative time like "in ten minutes".
            label (str): A short name
                shown when it rings.

        Returns:
            dict: The alarm that was set.
        """

    props = build_schema(f)["parameters"]["properties"]
    assert props["time"]["description"] == (
        'The alarm time in 24-hour HH:MM form, for example 07:30 '
        'or 18:45. Never a relative time like "in ten minutes".')
    assert props["label"]["description"] == "A short name shown when it rings."

    def g(count: int):
        """Count things.

        Args:
            count: How many to count.

        Returns:
            count: How many were counted.
        """

    props = build_schema(g)["parameters"]["properties"]
    assert props["count"]["description"] == "How many to count."


def test_an_undocumented_tool_has_no_description():
    def f(city: str):
        pass

    assert "description" not in build_schema(f)
    assert "description" not in build_schema(lambda city: city)


def test_a_model_is_a_tool_named_after_its_class():
    assert build_schema(Customer) == {"name": "Customer", "description": "A customer.",
                                      "parameters": pydantic.TypeAdapter(Customer).json_schema()}


def test_a_callable_object_is_described_by_its_call_method():
    class Thermostat:
        """Control the thermostat."""

        unit: str = "celsius"

        def __call__(self, temperature: int, room: str = "living room"):
            """Set the temperature.

            Args:
                temperature: Degrees to set.
            """
            return temperature

    thermostat = Thermostat()
    expected = pydantic.TypeAdapter(thermostat.__call__).json_schema()
    expected["properties"]["temperature"]["description"] = "Degrees to set."
    assert build_schema(thermostat) == {"name": "Thermostat", "description": "Set the temperature.",
                                        "parameters": expected}


def test_a_partial_is_refused():
    def search(query: str, db_host: str):
        "Search."

    with pytest.raises(TypeError, match="functools.partial"):
        build_schema(functools.partial(search, db_host="prod"))


def test_unknown_types_are_refused():
    class Opaque:
        pass

    def f(value: Opaque):
        pass

    with pytest.raises(pydantic.PydanticSchemaGenerationError):
        build_schema(f)


def test_the_validator_converts_the_json_arguments_and_calls_the_tool():
    def f(level: int, tags: typing.Set[str], pair: typing.Tuple[str, int], mode: Level,
          when: typing.Union[datetime.date, str]):
        return level, tags, pair, mode, when

    _, call = tool_spec(f)
    assert call({"level": "7", "tags": ["a", "b", "a"], "pair": ["x", "4"], "mode": 2, "when": "2026-04-07"}) == (
        7, {"a", "b"}, ("x", 4), Level.HIGH, datetime.date(2026, 4, 7))

    with pytest.raises(pydantic.ValidationError) as caught:
        call({"level": "high", "tags": [], "pair": ["x"], "mode": 2, "when": "x", "extra": 1})
    assert error_text(caught.value) == (
        "level: Input should be a valid integer, unable to parse string as an integer; "
        "pair.1: Field required; extra: Unexpected keyword argument")


def test_tool_decorator_preserves_callable_and_adds_triggers():
    @tool(triggers=["greet"])
    def greet(name: str) -> str:
        "Greet someone."
        return "hi " + name

    assert greet("bob") == "hi bob"
    assert greet._cactus_tool == {**build_schema(greet), "triggers": ["greet"]}


@pytest.mark.parametrize("signature", ["x: int, *rest: str", "x: int, /, y: int", "x: int, *args, **kwargs"])
def test_a_tool_takes_its_arguments_by_name(signature):
    namespace = {}
    exec(f"def f({signature}):\n    'Do it.'", namespace)
    with pytest.raises(TypeError, match="arguments by name"):
        build_schema(namespace["f"])


def test_keyword_arguments_follow_pydantic():
    def f(x: int, **extra: str):
        "Do it."

    assert build_schema(f)["parameters"] == pydantic.TypeAdapter(f).json_schema()


def test_an_async_tool_returns_its_coroutine_for_the_run_loop_to_await():
    import asyncio

    async def f(x: int):
        return x + 1

    assert asyncio.run(tool_spec(f)[1]({"x": "1"})) == 2


def test_numpy_and_sphinx_docstrings_describe_arguments():
    def numpy_style(minutes: int, label: str = ""):
        """Set a timer.

        Parameters
        ----------
        minutes : int
            How long it runs.
        label : str
            What to call it.

        Returns
        -------
        bool
        """

    def sphinx_style(minutes: int, label: str = ""):
        """Set a timer.

        :param minutes: How long it runs.
        :param str label: What to call it.
        :returns: whether it started
        """

    for fn in (numpy_style, sphinx_style):
        schema = build_schema(fn)
        properties = schema["parameters"]["properties"]
        assert schema["description"] == "Set a timer."
        assert properties["minutes"]["description"] == "How long it runs."
        assert properties["label"]["description"] == "What to call it."


def test_docstrings_keep_each_entry_and_section_apart():
    from cactus.agent.tools import _parse_doc

    assert _parse_doc("""Do it.

    Args:
        x: The x value.
        point (tuple(int, int)): The point.
        **kwargs: Extra options.

    Returns:
        Nothing.
    """) == ("Do it.", {"x": "The x value.", "point": "The point.", "kwargs": "Extra options."})
    assert _parse_doc("""Move it.

    Parameters
    ----------
    x, y : float
        Coordinates.
    """) == ("Move it.", {"x": "Coordinates.", "y": "Coordinates."})
    assert _parse_doc("""Get weather.

    Returns:
        The forecast.
    """) == ("Get weather.", {})
    assert _parse_doc("""Get weather.

    :param city: The city.

    Free text after the fields.
    """) == ("Get weather.", {"city": "The city."})


def test_the_decorator_takes_static_class_and_call_methods():
    import cactus

    class Kit:
        @tool(triggers=["static"])
        @staticmethod
        def scale(x: int) -> int:
            "Scale."
            return x * 2

        @tool(triggers=["class"])
        @classmethod
        def name(cls, x: int) -> str:
            "Name."
            return cls.__name__

    class Probe:
        @tool(triggers=["probe"])
        def __call__(self, x: int) -> int:
            "Probe."
            return x

    assert Kit.scale(2) == 4 and Kit.scale._cactus_tool["triggers"] == ["static"]
    assert tool_spec(Kit.name)[0]["triggers"] == ["class"] and "cls" not in tool_spec(Kit.name)[0]["parameters"]["properties"]
    assert tool_spec(Probe())[0]["triggers"] == ["probe"]
