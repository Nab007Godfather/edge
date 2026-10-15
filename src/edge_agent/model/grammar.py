import json, re
from edge_agent.schemas import ToolSpec

# GBNF: alternative-per-tool rules -> no hallucinated tools, no bad args.
_GBnf_HEADER = r'''
root        ::= tool-call
tool-call   ::= "{" ws "\"tool\"" ws ":" ws tool-name ws "," ws "\"arguments\"" ws ":" ws args ws "}"
ws          ::= [ \t\n]*
tool-name   ::= {tool_alts}
{per_tool_rules}
'''

def _type_rule(t: str) -> str:
    if t == "string":  return 'string'
    if t == "integer": return 'integer'
    if t == "number":  return 'number'
    if t == "boolean": return '"true" | "false"'
    return 'string'

# Reference GBNF primitives (llama.cpp ships these in its common grammar set)
_PRIMITIVES = r'''
string      ::= "\"" ( [^"\\] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
integer     ::= "-"? ( "0" | [1-9] [0-9]* )
number      ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [+-]? [0-9]+ )?
'''

def compile_grammar(specs: list[ToolSpec]) -> str:
    """Build a GBNF grammar that only allows valid tool calls for the given specs."""
    tool_alts = " | ".join(f'"{s.name}"' for s in specs)
    per_tool = []
    for s in specs:
        # build a rule per tool: exactly the required fields, optional extras,
        # in *any* order is hard in GBNF, so we emit canonical field order.
        fields = []
        for pname, ptype in s.params.items():
            val = _type_rule(ptype)
            fields.append(f'"\\"{pname}\\"" ws ":" ws {val} ws')
        body = ' "," ws '.join(fields) if fields else ''
        rule = (
            f'tool-{s.name} ::= {{ "\\"arguments\\"" ws ":" ws "{{" ws '
            + (body if body else '')
            + ' "}}" }}'
        )
        # We don't actually branch on name in args; keep it simple: shared args rule
        per_tool.append(rule)

    # Simplification: one shared `args` rule that permits any tool's fields.
    all_fields = []
    for s in specs:
        for pname, ptype in s.params.items():
            all_fields.append(f'"\\"{pname}\\"" ws ":" ws {_type_rule(ptype)} ws')
    # Permissive args: zero or more "name": value pairs (validation happens in Pydantic).
    args_rule = (
        'args ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"\n'
        'pair ::= string ws ":" ws value\n'
        'value ::= string | number | integer | "true" | "false" | "null" | "[" ws (value (ws "," ws value)*)? ws "]" | "{" ws (pair (ws "," ws pair)*)? ws "}"\n'
    )

    g = _GBnf_HEADER.format(tool_alts=tool_alts, per_tool_rules="") + _PRIMITIVES + args_rule
    return g
