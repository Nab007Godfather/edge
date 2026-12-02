import json
from collections import Counter

import pytest

from edge_agent.agent.loop import Agent
from edge_agent.schemas import ToolResult
from edge_agent.tools.builtin import TOOL_NAMES
from eval.harness import gate, run_items
from eval.loader import load
from eval.scoring import args_match, call_correct, wilson
from tests.fake_model import RoutingFakeLLM

ITEMS = load()


# --- dataset integrity ----------------------------------------------------------
def test_dataset_shape():
    assert len(ITEMS) == 120
    cats = Counter(i.category for i in ITEMS)
    assert cats == {"simple": 60, "paraphrase": 20, "multi_step": 10, "no_tool": 20,
                    "missing_args": 5, "unsupported": 5}
    tools = Counter(i.expected_tool for i in ITEMS if i.expected_tool)
    assert set(tools) == set(TOOL_NAMES) and min(tools.values()) >= 10


@pytest.mark.parametrize("item", [i for i in ITEMS if i.expected_tool], ids=lambda i: i.id)
def test_expected_call_is_valid_and_succeeds(registry, item):
    res = registry.call(item.expected_tool, item.expected_args or {})
    assert res.ok, res.error
    if item.expected_doc:
        assert res.output[0]["id"] == item.expected_doc


# --- scoring ----------------------------------------------------------------------
def test_wilson_matches_reference():
    ci = wilson(101, 120)
    assert ci["lo"] == pytest.approx(0.766, abs=1e-3) and ci["hi"] == pytest.approx(0.896, abs=1e-3)
    assert wilson(0, 0)["n"] == 0


@pytest.mark.parametrize("tool,exp,pred,ok", [
    ("calculator", {"expression": "17*23"}, {"expression": "17 * 23"}, True),
    ("get_weather", {"city": "Paris"}, {"city": "paris", "units": "metric"}, True),
    ("get_weather", {"city": "New York", "units": "imperial"}, {"city": "New York"}, False),
    ("convert_units", {"value": 10, "from_unit": "km", "to_unit": "mi"},
     {"value": 10.0, "from_unit": "kilometers", "to_unit": "miles"}, True),
    ("file_io", {"action": "write", "path": "a.txt", "content": "buy milk"},
     {"action": "write", "path": "./a.txt", "content": "Buy milk\n"}, True),
    ("file_io", {"action": "write", "path": "a.txt", "content": "buy milk"},
     {"action": "write", "path": "b.txt", "content": "buy milk"}, False),
])
def test_args_match(tool, exp, pred, ok):
    assert args_match(tool, exp, pred) is ok


@pytest.mark.parametrize("tool,exp,pred,ok", [
    ("calculator", {"expression": "0.15*2400"}, {"expression": "2400 * 15 / 100"}, True),
    ("calculator", {"expression": "17*23"}, {"expression": "17+23"}, False),
    ("sql_query", {"query": "SELECT name FROM employees ORDER BY salary DESC LIMIT 1"},
     {"query": "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 1"}, True),
    ("sql_query", {"query": "SELECT DISTINCT customer FROM orders WHERE product = 'Edge Gateway'"},
     {"query": "SELECT customer FROM orders WHERE product='Edge Gateway'"}, True),
    ("sql_query", {"query": "SELECT COUNT(*) FROM orders WHERE status = 'pending'"},
     {"query": "SELECT COUNT(*) FROM orders"}, False),
    ("search_docs", {"query": "VPN setup"}, {"query": "how to configure the vpn client"}, True),
    ("convert_units", {"value": 100, "from_unit": "f", "to_unit": "c"},
     {"value": 100, "from_unit": "F", "to_unit": "C"}, True),
])
def test_execution_equivalence(registry, tool, exp, pred, ok):
    pred_res = registry.call(tool, pred)
    assert call_correct(registry, tool, exp, pred, pred_res) is ok


# --- harness end-to-end with scripted models --------------------------------------
def _perfect_routes():
    routes = {}
    for it in ITEMS:
        if it.expected_tool:
            call = json.dumps({"tool": it.expected_tool, "arguments": it.expected_args})
            routes[it.prompt] = [call, "Done."]
        else:
            routes[it.prompt] = ["I can't do that without more information."]
    return routes


def test_perfect_model_scores_100(registry):
    agent = Agent(RoutingFakeLLM(_perfect_routes()), registry, use_grammar=False)
    res = run_items(agent, registry, ITEMS, progress=False)
    for m in ("task_accuracy", "tool_selection_accuracy", "argument_accuracy",
              "valid_json_rate", "schema_valid_rate", "no_tool_precision", "no_tool_recall"):
        assert res[m]["p"] == 1.0, (m, res["failures"][:3])
    assert res["failures"] == []


def test_failure_classification(registry):
    routes = _perfect_routes()
    routes["What's 17 times 23?"] = ['{"tool":"calculator","arguments":{"expression":"17+23"}}', "40"]
    routes["Hello, how are you?"] = ['{"tool":"get_weather","arguments":{"city":"London"}}', "ok"]
    routes["Read notes.txt."] = ["Sure, here it is."]
    routes["Convert 2 gallons to liters."] = ['{"tool":"set_timer","arguments":{}}'] * 3
    routes["Check the weather in Berlin."] = ['{"tool":"get_weather","arguments":{"city":'] * 3
    agent = Agent(RoutingFakeLLM(routes), registry, use_grammar=False)
    res = run_items(agent, registry, ITEMS, progress=False)
    kinds = {f["id"]: f["failure"] for f in res["failures"]}
    assert kinds == {"c01": "wrong_arguments", "n01": "spurious_tool_call",
                     "f02": "missed_tool_call", "u08": "hallucinated_tool",
                     "w08": "invalid_json"}
    assert res["task_accuracy"]["k"] == 115
    assert res["hallucinated_tool_calls"] == 3


def test_gate(tmp_path):
    base = {"dataset_sha256": "x", "n": 120, "task_accuracy": {"p": 0.80},
            "tool_selection_accuracy": {"p": 0.90}}
    p = tmp_path / "b.json"
    p.write_text(json.dumps(base))
    ok = {**base, "task_accuracy": {"p": 0.77}, "tool_selection_accuracy": {"p": 0.90}}
    bad = {**base, "task_accuracy": {"p": 0.70}, "tool_selection_accuracy": {"p": 0.90}}
    assert gate(ok, str(p), 0.05) == []
    assert len(gate(bad, str(p), 0.05)) == 1


def test_first_decision_mode_matches_full_turn(registry):
    a = Agent(RoutingFakeLLM(_perfect_routes()), registry, use_grammar=False)
    fast = run_items(a, registry, ITEMS, progress=False, full_turn=False)
    assert fast["task_accuracy"]["p"] == 1.0
