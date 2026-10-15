# tests/test_schema.py
from edge_agent.model.grammar import compile_grammar
from edge_agent.tools.builtin import build_registry

def test_grammar_mentions_all_tools():
    g = compile_grammar(build_registry().specs())
    for name in ["get_time", "calculator", "set_timer", "search_notes"]:
        assert name in g
