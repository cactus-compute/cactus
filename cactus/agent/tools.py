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
_SPHINX = re.compile(r"(?ms)^[ \t]*:param[ \t]+(?:[^:\n]*[ \t])?(\w+):(.*?)(?=^[ \t]*:|\Z)")
_RULE = re.compile(r"[ \t]*-{3,}[ \t]*")


def _indent(line):
    return len(line) - len(line.lstrip())


def _entries(lines, base, pattern):
    args, name, depth = {}, None, None
    for at, line in enumerate(lines):
        if not line.strip():
            continue
        if _indent(line) < base or (at + 1 < len(lines) and _RULE.fullmatch(lines[at + 1])):
            break
        match = pattern.match(line.strip())
        if match and (depth is None or _indent(line) <= depth):
            name, depth = match.group(1), _indent(line)
            args[name] = (match.group(2) or "").strip()
        elif name:
            args[name] = (args[name] + " " + line.strip()).strip()
    return args


def _parse_doc(doc):
    """Split a docstring into its summary and per-argument descriptions.

    Google (``Args:``), NumPy (``Parameters`` over a dashed rule) and Sphinx
    (``:param name:``) docstrings are read.
    """
    text = inspect.cleandoc(doc or "")
    google, numpy, sphinx = _GOOGLE.search(text), _NUMPY.search(text), _SPHINX.search(text)
    starts = [m.start() for m in (google, numpy, sphinx) if m]
    summary = " ".join(line.strip() for line in text[:min(starts, default=len(text))].splitlines() if line.strip())
    args = {}
    if numpy:
        lines = text[numpy.end():].splitlines()[1:]
        args = _entries(lines, _indent(numpy.group(1)), re.compile(r"(\w+)\s*(?::.*)?()$"))
    elif google:
        lines = text[google.end():].splitlines()[1:]
        args = _entries(lines, _indent(google.group(1)) + 1, re.compile(r"(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)"))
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
        target._cactus_triggers = list(triggers or [])
        parameters = list(inspect.signature(target).parameters)
        if not (parameters and parameters[0] in ("self", "cls")):
            schema = build_schema(target)
            if triggers:
                schema["triggers"] = list(triggers)
            target._cactus_tool = schema
        return target
    return attach(fn) if fn is not None else attach
