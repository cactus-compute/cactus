from __future__ import annotations

import datetime
import json
import re


class ExtractionValidationError(ValueError):
    """Extracted values are not grounded in the input."""


_DATE_FACT = re.compile(r"(?<![A-Za-z])date:|\d{4}-\d{2}-\d{2}")


def _with_date_fact(system: str) -> str:
    """Prefix the local date fact unless the caller already supplied one."""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %a %H:%M")
    if system.lstrip().startswith("{"):
        try:
            facts = json.loads(system)
        except ValueError:
            return system
        if not isinstance(facts, dict) or any(key.lower() == "date" for key in facts) or _DATE_FACT.search(system):
            return system
        return json.dumps({"date": stamp, **facts}, ensure_ascii=False)
    if _DATE_FACT.search(system):
        return system
    return "date: " + stamp + ("; " + system if system.strip() else "")


def _ungrounded_paths(response):
    names = {str(call.get("name")) for key in ("function_calls", "suppressed_calls")
             for call in response.get(key) or []}
    grouped = {}
    for flag in (response.get("validation") or {}).get("ungrounded") or []:
        flag = str(flag)
        tool = max((name for name in names if flag == name or flag.startswith(name + ".")), key=len, default=None)
        tool = tool or flag.partition(".")[0]
        grouped.setdefault(tool, set()).add(flag[len(tool) + 1:] or tool)
    return grouped


def _validate_extraction(response):
    flagged = sorted({path for paths in _ungrounded_paths(response).values() for path in paths})
    if (response.get("validation") or {}).get("negation"):
        flagged.append("negated request")
    if flagged:
        raise ExtractionValidationError(
            f"extraction returned values not grounded in the input: {', '.join(flagged)}")
