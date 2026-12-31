import json

import cactus

_agents = {}


def agent_for(module):
    key = module.__name__
    if key not in _agents:
        _agents[key] = cactus.Needle(tools=module.TOOLS, system=module.SYSTEM)
    return _agents[key]


def _fold(value):
    if isinstance(value, str):
        return value.casefold()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _fold(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_fold(v) for v in value]
    return value


def _key(call, properties):
    # Keep the existing tolerance for enum labels and numeric spelling, but
    # a copied message must retain the user's capitalization.
    folded = _fold(call)
    if isinstance(call, dict) and isinstance(call.get("arguments"), dict):
        params = properties.get(folded.get("name"), {})
        for name, value in call["arguments"].items():
            if isinstance(value, str) and "enum" not in params.get(name, {}):
                folded["arguments"][name] = value
    return json.dumps(folded, sort_keys=True)


def run_tests(module, min_confidence=0.0, verbose=True):
    """Run an environment's frozen acceptance suite against the shipped engine.
    The default scores raw model output; passing e.g. min_confidence=0.4 applies
    the production contract (act on a call only at or above the threshold,
    otherwise treat it as a refusal)."""
    agent = agent_for(module)
    schemas = [fn._cactus_tool for fn in module.TOOLS]
    properties = {s["name"].casefold(): s["parameters"]["properties"] for s in schemas}
    failures, critical_failures = [], []
    for case in module.TEST_CASES:
        agent.reset()
        response = agent.complete(case["query"])
        got = response.get("function_calls") or []
        validation = response.get("validation") or {}
        if got and (validation.get("ungrounded") or validation.get("negation")):
            got = []
        if got and response.get("confidence", 0.0) < min_confidence:
            got = []
        want = case["calls"]
        ok = sorted(_key(c, properties) for c in got) == sorted(_key(c, properties) for c in want)
        if not ok:
            failures.append(case)
            if case.get("critical"):
                critical_failures.append(case)
            if verbose:
                print(f"FAIL [{case['category']}] {case['query']}")
                print(f"  want {json.dumps(want)}")
                print(f"  got  {json.dumps(got)}")
    passed = len(module.TEST_CASES) - len(failures)
    print(f"{passed}/{len(module.TEST_CASES)} passed, {len(critical_failures)} critical failures "
          f"(confidence gate {min_confidence})")
    return passed >= round(0.9 * len(module.TEST_CASES)) and not critical_failures
