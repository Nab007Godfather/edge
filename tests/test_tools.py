# tests/test_tools.py
from edge_agent.tools.builtin import build_registry

def test_calculator_ok():
    r = build_registry().call("calculator", {"expression": "2+3*4"})
    assert r.ok and r.output == 14

def test_calculator_rejects_code():
    r = build_registry().call("calculator", {"expression": "__import__('os')"})
    assert not r.ok

def test_unknown_tool():
    r = build_registry().call("nope", {})
    assert not r.ok and "unknown tool" in r.error

def test_bad_args():
    r = build_registry().call("set_timer", {"seconds": "abc"})
    assert not r.ok  # TypeError caught
