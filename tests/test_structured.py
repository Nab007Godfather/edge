"""Call formats, few-shot prompts, the probability router and SQL params."""
import json

import pytest

from edge_agent.agent.loop import Agent, few_shot_block, parse_tool_call
from edge_agent.model.grammar import compile_grammar
from tests.fake_model import FakeLLM
from tests.gbnf_regex import grammar_accepts

CALC_LEGACY = '{"tool":"calculator","arguments":{"expression":"2+2"}}'
CALC_NATIVE = '{"name":"calculator","parameters":{"expression":"2+2"}}'


# --- call formats --------------------------------------------------------------

def test_native_grammar_uses_llama_keys(registry):
    native = compile_grammar(registry.specs(), call_format="native")
    legacy = compile_grammar(registry.specs())
    assert grammar_accepts(native, CALC_NATIVE) and not grammar_accepts(native, CALC_LEGACY)
    assert grammar_accepts(legacy, CALC_LEGACY) and not grammar_accepts(legacy, CALC_NATIVE)


@pytest.mark.parametrize("text", [CALC_LEGACY, CALC_NATIVE])
def test_parser_accepts_both_formats(text):
    status, call = parse_tool_call(text)
    assert status == "tool" and call.tool == "calculator"
    assert call.arguments == {"expression": "2+2"}


def test_native_prompt_layout(registry):
    a = Agent(FakeLLM([]), registry, call_format="native")
    msgs = a._messages([{"role": "user", "content": "first"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "second"}])
    assert "Available tools" not in msgs[0]["content"]        # tools are not in the system prompt
    assert msgs[1]["content"].startswith("Given the following functions")
    assert msgs[1]["content"].endswith("first")
    assert '"name": "sql_query"' in msgs[1]["content"]
    assert msgs[3]["content"] == "second"                     # only the first user turn


def test_native_history_uses_name_parameters_and_ipython_role(registry):
    llm = FakeLLM([CALC_NATIVE, "It is 4."])
    out = Agent(llm, registry, call_format="native").step("2+2?")
    assert out["reply"] == "It is 4."
    roles = [m["role"] for m in out["history"]]
    assert roles == ["user", "assistant", "ipython", "assistant"]
    assert json.loads(out["history"][1]["content"]) == {
        "name": "calculator", "parameters": {"expression": "2+2"}}
    # the stored history never carries the tool preamble
    assert out["history"][0]["content"] == "2+2?"


def test_few_shot_examples_follow_the_call_format(registry):
    assert '{"tool": "get_weather"' in few_shot_block("legacy")
    assert '{"name": "get_weather"' in few_shot_block("native")
    assert "Examples:" in Agent(FakeLLM([]), registry, few_shot=True).system_prompt
    assert "Examples:" not in Agent(FakeLLM([]), registry).system_prompt


def test_bad_options_are_rejected(registry):
    with pytest.raises(ValueError):
        Agent(FakeLLM([]), registry, call_format="xml")
    with pytest.raises(ValueError):
        Agent(FakeLLM([]), registry, router="maybe")


# --- probability router -------------------------------------------------------------

class ScoringLLM(FakeLLM):
    def __init__(self, script, scores):
        super().__init__(script)
        self.scores = scores
        self.scored = 0

    def option_logprobs(self, messages, options):
        self.scored += 1
        return {o: self.scores.get(o, -20.0) for o in options}


def test_prob_router_forces_confident_tool(registry):
    llm = ScoringLLM([CALC_LEGACY, "4."], {"calculator": -0.01, "none": -5.0})
    a = Agent(llm, registry, router="prob", router_threshold=0.9)
    out = a.step("two plus two")
    assert out["routes"][0]["choice"] == "calculator" and out["routes"][0]["override"]
    assert llm.calls[0]["grammar"] == a.tool_grammars["calculator"]
    assert llm.calls[1]["grammar"] == a.grammar     # later steps: no routing
    assert llm.scored == 1


def test_prob_router_leaves_unsure_or_none_to_the_model(registry):
    for scores in ({"calculator": -0.7, "none": -0.7},      # tie
                   {"calculator": -1.0, "none": -1.2},      # below threshold
                   {"none": -0.01, "calculator": -6.0}):    # confident none
        llm = ScoringLLM(["Hello!"], scores)
        a = Agent(llm, registry, router="prob", router_threshold=0.9)
        out = a.step("hi")
        assert out["reply"] == "Hello!" and not out["routes"][0]["override"]
        assert llm.calls[0]["grammar"] == a.grammar


def test_prob_router_without_scoring_support_runs_normally(registry):
    llm = FakeLLM(["Hello!"])
    a = Agent(llm, registry, router="prob")
    out = a.step("hi")
    assert out["routes"] == [None] and llm.calls[0]["grammar"] == a.grammar


# --- SQL params ----------------------------------------------------------------------

def test_sql_params_grammar_and_execution(registry):
    g = compile_grammar(registry.specs())
    call = ('{"tool":"sql_query","arguments":{"query":"SELECT name FROM employees '
            'WHERE city = ?","params":["Berlin"]}}')
    assert grammar_accepts(g, call)
    assert not grammar_accepts(g, call.replace('["Berlin"]', '"Berlin"'))   # must be a list
    res = registry.call("sql_query", {"query": "SELECT name FROM employees WHERE city = ?",
                                      "params": ["Berlin"]})
    assert res.ok and ["Alice Moreno"] in res.output["rows"]


def test_sql_params_wrong_count_is_a_tool_error(registry):
    res = registry.call("sql_query", {"query": "SELECT 1 WHERE 1 = ?", "params": []})
    assert not res.ok and res.error_kind == "tool_error"
