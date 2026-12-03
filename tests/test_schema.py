"""Grammar tests. The language tests use a GBNF->regex translator, so they run
without llama.cpp; the llama.cpp parse test runs only where it is installed."""
import re

import pytest

from edge_agent.model.grammar import PROSE_ONLY_GRAMMAR, compile_grammar, compile_router_grammar
from edge_agent.schemas import ToolSpec
from edge_agent.tools.builtin import TOOL_NAMES
from tests.gbnf_regex import grammar_accepts


def test_grammar_mentions_all_tools_quoted(registry):
    g = compile_grammar(registry.specs())
    for name in TOOL_NAMES:
        # tool names must be emitted as JSON strings, i.e. with escaped quotes
        assert f'"\\"{name}\\""' in g


def test_grammar_rule_names_are_valid(registry):
    g = compile_grammar(registry.specs())
    for line in g.splitlines():
        if "::=" in line:
            name = line.split("::=")[0].strip()
            assert re.fullmatch(r"[a-z0-9-]+", name), name


def test_required_args_are_not_optional():
    spec = ToolSpec(name="t", description="", params={"a": "string", "b": "integer"},
                    required=["a"])
    g = compile_grammar([spec])
    args = next(l for l in g.splitlines() if l.startswith("tool-t-args"))
    assert '"\\"a\\"" ws ":" ws string' in args
    assert "( ws \",\" ws tool-t-opt-0 )?" in args


def test_no_prose_mode():
    spec = ToolSpec(name="t", description="", params={}, required=[])
    g = compile_grammar([spec], allow_prose=False)
    assert g.startswith("root ::= tool-call\n") and "prose" not in g


def test_grammar_parses_in_llama_cpp(registry):
    llama_cpp = pytest.importorskip("llama_cpp", reason="llama-cpp-python not installed")
    llama_cpp.LlamaGrammar.from_string(compile_grammar(registry.specs()), verbose=False)
    llama_cpp.LlamaGrammar.from_string(PROSE_ONLY_GRAMMAR, verbose=False)


def test_prose_only_grammar_rejects_json():
    assert grammar_accepts(PROSE_ONLY_GRAMMAR, "The answer is 4.")
    assert not grammar_accepts(PROSE_ONLY_GRAMMAR, '{"tool":"calculator"}')


@pytest.mark.parametrize("text,ok", [
    ('{"tool": "calculator", "arguments": {"expression": "2+2"}}', True),
    ('{"tool":"get_weather","arguments":{"city":"Paris","units":"imperial"}}', True),
    ('{"tool":"get_weather","arguments":{"city":"Paris"}}', True),
    ('{"tool":"search_docs","arguments":{"query":"pto","top_k":3}}', True),
    ('{"tool":"file_io","arguments":{"action":"list"}}', True),
    ('{"tool":"file_io","arguments":{"action":"write","content":"x"}}', True),
    ('{"tool":"convert_units","arguments":{"value":1.5,"from_unit":"km","to_unit":"mi"}}', True),
    ("Hello! How can I help?", True),
    ('{"tool":"set_timer","arguments":{"seconds":3}}', False),           # hallucinated tool
    ('{"tool":"calculator","arguments":{}}', False),                     # missing required
    ('{"tool":"calculator","arguments":{"expr":"1"}}', False),           # unknown arg
    ('{"tool":"get_weather","arguments":{"city":"Paris","units":"kelvin"}}', False),  # enum
    ('{"tool":"convert_units","arguments":{"value":"1","from_unit":"km","to_unit":"mi"}}', False),
    ('{"tool": calculator, "arguments": {"expression": "1"}}', False),   # unquoted name
    ("Sure! {\"tool\": \"calculator\"}", False),                         # lead-in + bad call
    ('I will use the calculator: {"tool":"calculator","arguments":{"expression":"2+2"}}', True),
    ('Sure! {"tool":"set_timer","arguments":{"seconds":3}}', False),    # lead-in + fake tool
    ('Here: {"tool":"calculator","arguments":{"expression":"1"}} done', False),  # trailing text
    (r'''{"tool":"sql_query","arguments":{"query":"SELECT 1 WHERE city = \'Berlin\'"}}''', True),
    ('{"tool":"sql_query","arguments":{"query":"SELECT 1 WHERE city = \'Berlin\'"}}', True),
    (r'''{"tool":"sql_query","arguments":{"query":"bad \q escape"}}''', False),
    # sql strings may not stop on an operator or whitespace (seen: 'WHERE city = ')
    ('{"tool":"sql_query","arguments":{"query":"SELECT COUNT(*) FROM employees WHERE department = "}}', False),
    ('{"tool":"sql_query","arguments":{"query":"SELECT 1 FROM t WHERE d >="}}', False),
    ('{"tool":"sql_query","arguments":{"query":"SELECT 1 FROM t WHERE d = (x"}}', True),
    ('{"tool":"sql_query","arguments":{"query":"SELECT * FROM t WHERE d = ("}}', False),
    ('{"tool":"sql_query","arguments":{"query":"SELECT COUNT(*) FROM employees"}}', True),
    (r'''{"tool":"sql_query","arguments":{"query":"SELECT 1 FROM t WHERE c = \"Berlin\""}}''', True),
    (r'''{"tool":"sql_query","arguments":{"query":"SELECT 1 FROM t WHERE c = \'Berlin\'"}}''', True),
    # doubled escape seen from the model: reaches SQLite as \'Berlin\
    (r'''{"tool":"sql_query","arguments":{"query":"SELECT 1 FROM t WHERE c = \\'Berlin\\"}}''', False),
    # plain string args are unaffected
    ('{"tool":"search_docs","arguments":{"query":"pto = "}}', True),
])
def test_grammar_language(registry, text, ok):
    assert grammar_accepts(compile_grammar(registry.specs()), text) is ok


def test_router_grammar_admits_only_tool_names_or_none(registry):
    g = compile_router_grammar(registry.specs())
    for name in [s.name for s in registry.specs()] + ["none"]:
        assert grammar_accepts(g, name)
    for bad in ["None", "set_timer", "I'm not sure", "search_docs please"]:
        assert not grammar_accepts(g, bad)
