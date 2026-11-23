from __future__ import annotations

import asyncio
import concurrent.futures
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


def _parse_doc(doc):
    if not doc:
        return "", {}
    lines = doc.strip("\n").splitlines()
    heads = ("args:", "arguments:", "parameters:", "params:")
    desc, args, i = [], {}, 0
    while i < len(lines) and lines[i].strip().lower() not in heads:
        desc.append(lines[i].strip())
        i += 1
    head = _indent(lines[i]) if i < len(lines) else 0
    name, depth = None, 0
    for line in lines[i + 1:]:
        if not line.strip():
            continue
        if _indent(line) <= head and re.match(r"\s*[A-Za-z][\w ]*:\s*$", line):
            break
        m = re.match(r"\s+(\w+)\s*(?:\([^)]*\))?\s*:\s*(.+)", line)
        if m and (name is None or _indent(line) <= depth):
            name, depth = m.group(1), _indent(line)
            args[name] = m.group(2).strip()
        elif name and _indent(line) > depth:
            args[name] += " " + line.strip()
    return " ".join(w for w in desc if w).strip(), args


def _indent(line):
    return len(line) - len(line.lstrip())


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


async def _awaited(awaitable):
    return await awaitable


def _result(value):
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_awaited(value))
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, _awaited(value)).result()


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
        return _result(adapter.validate_json(json.dumps(arguments)))

    return schema, call


def build_schema(fn: Callable) -> dict:
    return tool_spec(fn)[0]


def error_text(exc: Exception) -> str:
    if isinstance(exc, pydantic.ValidationError):
        return "; ".join(f"{'.'.join(map(str, error['loc'])) or 'arguments'}: {error['msg']}"
                         for error in exc.errors())
    return str(exc)


def tool(fn: Callable | None = None, *, triggers: list[str] | None = None) -> Callable:
    def attach(target: Callable) -> Callable:
        schema = build_schema(target)
        if triggers:
            schema["triggers"] = list(triggers)
        target._cactus_tool = schema
        return target
    return attach(fn) if fn is not None else attach
