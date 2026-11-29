from __future__ import annotations

import functools
import inspect
import json
import re
from typing import Any, Callable

import pydantic
from pydantic_core import PydanticUndefined


def Field(default: Any = PydanticUndefined, *, description=None, enum=None, const=PydanticUndefined,
          ge=None, le=None, gt=None, lt=None, multiple_of=None,
          min_length=None, max_length=None, pattern=None, format=None,
          min_items=None, max_items=None, unique_items=None):
    extra = {key: value for key, value in (("enum", None if enum is None else list(enum)),
                                           ("format", format), ("uniqueItems", unique_items))
             if value is not None}
    if const is not PydanticUndefined:
        extra["const"] = const
    return pydantic.Field(default, description=description, ge=ge, le=le, gt=gt, lt=lt,
                          multiple_of=multiple_of, pattern=pattern,
                          min_length=min_items if min_length is None else min_length,
                          max_length=max_items if max_length is None else max_length,
                          json_schema_extra=extra or None)


_GOOGLE = re.compile(r"(?im)^([ \t]*)(?:args|arguments|parameters|params):[ \t]*$")
_NUMPY = re.compile(r"(?im)^([ \t]*)parameters[ \t]*\n[ \t]*-{3,}[ \t]*$")
_SPHINX = re.compile(r"(?ms)^[ \t]*:param[ \t]+(?:[^:\n]*[ \t])?(\w+):(.*?)(?=^[ \t]*:|^[ \t]*$|\Z)")
_SECTION = re.compile(r"(?im)^[ \t]*(?:(?:args|arguments|parameters|params|returns?|yields?|raises?|examples?|notes?|"
                      r"attributes|warnings?|see also|references|todo)[ \t]*:?[ \t]*\n[ \t]*-{3,}[ \t]*$|"
                      r"(?:args|arguments|parameters|params|returns?|yields?|raises?|examples?|notes?|attributes|"
                      r"warnings?|see also|references|todo):[ \t]*$|:(?:param|type|returns?|rtype|raises?)\b)")
_GOOGLE_ENTRY = re.compile(r"(\*{0,2}\w+)\s*(?:\((?:[^()]|\([^()]*\))*\))?\s*:\s*(.*)")
_NUMPY_ENTRY = re.compile(r"(\*{0,2}\w+(?:\s*,\s*\*{0,2}\w+)*)\s*(?::.*)?()$")
_RULE = re.compile(r"[ \t]*-{3,}[ \t]*")


def _indent(line):
    return len(line) - len(line.lstrip())


def _entries(lines, base, pattern):
    args, names, depth = {}, [], None
    for at, line in enumerate(lines):
        if not line.strip():
            continue
        if _indent(line) < base or (at + 1 < len(lines) and _RULE.fullmatch(lines[at + 1])):
            break
        match = pattern.match(line.strip())
        if match and (depth is None or _indent(line) <= depth):
            names, depth = [part.strip().lstrip("*") for part in match.group(1).split(",")], _indent(line)
            for name in names:
                args[name] = (match.group(2) or "").strip()
        elif names:
            for name in names:
                args[name] = (args[name] + " " + line.strip()).strip()
    return args


def _parse_doc(doc):
    text = inspect.cleandoc(doc or "")
    google, numpy, section = _GOOGLE.search(text), _NUMPY.search(text), _SECTION.search(text)
    summary = " ".join(line.strip() for line in text[:section.start() if section else len(text)].splitlines() if line.strip())
    args = {}
    if numpy:
        lines = text[numpy.end():].splitlines()[1:]
        args = _entries(lines, _indent(numpy.group(1)), _NUMPY_ENTRY)
    elif google:
        lines = text[google.end():].splitlines()[1:]
        args = _entries(lines, _indent(google.group(1)) + 1, _GOOGLE_ENTRY)
    for match in _SPHINX.finditer(text):
        args[match.group(1)] = " ".join(match.group(2).split())
    return summary, {name: value for name, value in args.items() if value}


def _target(fn):
    if isinstance(fn, functools.partial):
        raise TypeError("a functools.partial cannot be a tool, because the model could override "
                        "the arguments it binds. Wrap it in a function that takes only the "
                        "arguments the model should fill.")
    if inspect.isroutine(fn) or inspect.isclass(fn):
        return fn.__name__, fn.__doc__, fn
    return type(fn).__name__, fn.__call__.__doc__ or type(fn).__doc__, fn.__call__


def _adapter(name, target):
    reason = (f"{name} cannot be a tool: the model passes arguments by name, so a tool cannot take "
              "positional-only parameters or *args")
    try:
        adapter = pydantic.TypeAdapter(target)
        parameters = adapter.json_schema()
    except pydantic.errors.PydanticInvalidForJsonSchema as exc:
        raise TypeError(reason) from exc
    if parameters.get("type") != "object":
        raise TypeError(reason)
    return adapter, parameters


def tool_spec(fn: Callable) -> tuple[dict, Callable[[dict], Any]]:
    name, doc, target = _target(fn)
    adapter, parameters = _adapter(name, target)
    description, arg_docs = _parse_doc(doc)
    properties = parameters.get("properties", {})
    for arg, text in arg_docs.items():
        if arg in properties:
            properties[arg].setdefault("description", text)
    schema = {"name": name}
    if description:
        schema["description"] = description
    schema["parameters"] = parameters
    triggers = getattr(target, "_cactus_triggers", None)
    if triggers:
        schema["triggers"] = list(triggers)

    def call(arguments: dict) -> Any:
        return adapter.validate_json(json.dumps(arguments))

    return schema, call


def build_schema(fn: Callable) -> dict:
    return tool_spec(fn)[0]


def error_text(exc: Exception) -> str:
    if isinstance(exc, pydantic.ValidationError):
        return "; ".join(f"{'.'.join(map(str, error['loc'])) or 'arguments'}: {error['msg']}"
                         for error in exc.errors())
    return str(exc)


def tool(fn: Callable | None = None, *, triggers: list[str] | None = None) -> Callable:
    """Mark a function as a tool. A method is described once it is bound to its instance."""
    def attach(target: Callable) -> Callable:
        function = target.__func__ if isinstance(target, (staticmethod, classmethod)) else target
        function._cactus_triggers = list(triggers or [])
        parameters = list(inspect.signature(function).parameters)
        if not isinstance(target, classmethod) and not (parameters and parameters[0] in ("self", "cls")):
            function._cactus_tool = build_schema(function)
        return target
    return attach(fn) if fn is not None else attach
