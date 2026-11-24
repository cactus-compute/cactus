from __future__ import annotations

import datetime
import re


class ExtractionValidationError(ValueError):
    """Extracted values are not grounded in the input."""


_DATE_FACT = re.compile(r"(?<![A-Za-z])date:|\d{4}-\d{2}-\d{2}")


def _with_date_fact(system: str) -> str:
    """Prefix the local date fact unless the caller already supplied one."""
    if _DATE_FACT.search(system) or system.lstrip().startswith("{"):
        return system
    fact = datetime.datetime.now().strftime("date: %Y-%m-%d %a %H:%M")
    return fact + "; " + system if system.strip() else fact


def _ungrounded_paths(response):
    grouped = {}
    for name in (response.get("validation") or {}).get("ungrounded") or []:
        tool, _, path = str(name).partition(".")
        grouped.setdefault(tool, set()).add(path or tool)
    return grouped


def _validate_extraction(response):
    flagged = sorted({path for paths in _ungrounded_paths(response).values() for path in paths})
    if (response.get("validation") or {}).get("negation"):
        flagged.append("negated request")
    if flagged:
        raise ExtractionValidationError(
            f"extraction returned values not grounded in the input: {', '.join(flagged)}")
