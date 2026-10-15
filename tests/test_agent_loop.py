# tests/test_agent_loop.py
import json
from edge_agent.agent.loop import Agent
from edge_agent.tools.builtin import build_registry
from tests.fake_model import FakeLLM

def _script(*msgs): return FakeLLM(list(msgs))

def test_single_tool_call():
    llm = _script(
        '{"tool":"calculator","arguments":{"expression":"2+2"}}',
        'The answer is 4.',
    )
    a = Agent(llm, build_registry(), use_grammar=False)
    out = a.step("What's 2+2?")
    assert out["reply"] == "The answer is 4."
    assert out["trace"][0]["result"]["output"] == 4

def test_direct_answer_no_tool():
    llm = _script("Hi there!")
    a = Agent(llm, build_registry(), use_grammar=False)
    out = a.step("Hi")
    assert out["reply"] == "Hi there!"
    assert out["trace"] == []

def test_retry_cap_on_bad_tool():
    # Model keeps calling an unknown tool; loop must cap and return gracefully.
    llm = _script(
        '{"tool":"nope","arguments":{}}',
        '{"tool":"nope","arguments":{}}',
        '{"tool":"nope","arguments":{}}',
        '{"tool":"nope","arguments":{}}',
    )
    a = Agent(llm, build_registry(), use_grammar=False, max_tool_retries=2)
    out = a.step("go")
    assert "couldn't complete" in out["reply"]

def test_invalid_json_falls_back_to_prose():
    llm = _script("not json at all")
    a = Agent(llm, build_registry(), use_grammar=False)
    out = a.step("hi")
    assert out["reply"] == "not json at all"
