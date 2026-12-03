"""Compile ToolSpecs into a GBNF grammar for llama.cpp constrained decoding.

The grammar allows exactly two kinds of output:

* a tool call  {"tool": "<name>", "arguments": {...}}  where <name> is a
  registered tool and the arguments object is typed *per tool*: required
  params first (in declaration order), then any subset of optional params
  (in declaration order), enums restricted to their allowed values;
* plain prose that contains no "{" (so a reply can never be a half-JSON blob);
* a short prose lead-in followed by a tool call ("I'll use the calculator: {...}").
  Small models like to announce a call before making it; without this branch
  the first prose token commits them to prose, "{" is banned, and they emit a
  brace-less imitation of the call that never executes. The lead-in still
  cannot contain "{", so the first "{" always starts the (fully typed) call.

Strings also accept \' (invalid JSON, but a common way for models to write
single-quoted SQL literals inside a JSON string); parse_tool_call turns it
back into '. Note: the "WHERE city = " truncations seen in eval were not caused
by this - the model wrote a double-quoted value that ended the JSON string,
even without a grammar; the sql_query description now asks for single quotes.

Hallucinated tools, unknown argument names, wrong JSON types, missing required
arguments and malformed JSON are therefore all impossible under the grammar.
"""
from __future__ import annotations

import json
import re

from edge_agent.schemas import ToolSpec

_PRIMITIVES = r'''
ws      ::= ( " " | "\n" [ \t]{0,8} )?
string  ::= "\"" char* "\""
char    ::= [^"\\\x00-\x1f] | "\\" ( ["\\/bfnrt'] | "u" [0-9a-fA-F]{4} )
integer ::= "-"? ( "0" | [1-9] [0-9]{0,15} )
number  ::= integer ( "." [0-9]{1,15} )? ( [eE] [+-]? [0-9]{1,3} )?
boolean ::= "true" | "false"
sql     ::= "\"" sql-char* sql-end "\""
sql-char ::= [^"\\\x00-\x1f] | sql-esc
sql-end ::= [^"\\\x00-\x1f =<>!,(] | sql-esc
sql-esc ::= "\\" ( ["/bfnrt'] | "u" [0-9a-fA-F]{4} )
list    ::= "[" ws ( list-item ( ws "," ws list-item )* )? ws "]"
list-item ::= string | number
'''
# "sql" is a JSON string with two extra rules, both from Llama 3.2 3B output:
# * it may not end in whitespace or an operator. The model wrote
#   `WHERE city = "` and closed the string there (with or without a grammar,
#   ignoring a prompt asking for single quotes); a complete SELECT never ends
#   that way, so the closing quote is not allowed at that point.
# * no \\ escape (a literal backslash). Given the first rule, the model wrote
#   `\\'Berlin\\` - a doubled \' - which reached SQLite as `\'Berlin\`. A
#   SELECT has no use for backslashes; \' and \" stay allowed.

PROSE_RULE = 'prose ::= [^{]+'
PROSE_ONLY_GRAMMAR = "root ::= prose\n" + PROSE_RULE + "\n"


def _lit(s: str) -> str:
    """A GBNF string literal matching `s` exactly."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rule_name(*parts: str) -> str:
    return "-".join(re.sub(r"[^a-zA-Z0-9]+", "-", p).strip("-").lower() for p in parts)


def _value_rule(spec: ToolSpec, pname: str) -> str:
    enum = spec.enum_values(pname)
    if enum:
        return "( " + " | ".join(_lit(json.dumps(v)) for v in enum) + " )"
    t = spec.params[pname]
    if t in ("string", "integer", "number", "boolean", "sql", "list"):
        return t
    raise ValueError(f"{spec.name}.{pname}: unsupported type {t!r}")


def _kv(spec: ToolSpec, pname: str) -> str:
    return f'{_lit(json.dumps(pname))} ws ":" ws {_value_rule(spec, pname)}'


# JSON keys of a tool call: our original format, and the one Llama 3.x was
# trained on for JSON tool calling ({"name": ..., "parameters": ...}).
CALL_KEYS = {"legacy": ("tool", "arguments"), "native": ("name", "parameters")}


def _tool_rules(spec: ToolSpec, args_key: str = "arguments") -> tuple[str, list[str]]:
    """Return (call-rule-name, rules) for one tool."""
    base = _rule_name("tool", spec.name)
    required = [p for p in spec.params if p in spec.required]
    optional = [p for p in spec.params if p not in spec.required]
    rules: list[str] = []

    # opt-i matches a non-empty, order-preserving subset of optional[i:]
    opt_names = [_rule_name(base, "opt", str(i)) for i in range(len(optional))]
    for i, pname in enumerate(optional):
        if i + 1 < len(optional):
            nxt = opt_names[i + 1]
            rules.append(f'{opt_names[i]} ::= {_kv(spec, pname)} ( ws "," ws {nxt} )? | {nxt}')
        else:
            rules.append(f"{opt_names[i]} ::= {_kv(spec, pname)}")

    if required:
        body = ' ws "," ws '.join(_kv(spec, p) for p in required)
        if optional:
            body += f' ( ws "," ws {opt_names[0]} )?'
    elif optional:
        body = f"( {opt_names[0]} )?"
    else:
        body = ""

    args = _rule_name(base, "args")
    rules.append(f'{args} ::= "{{" ws {body} ws "}}"' if body else f'{args} ::= "{{" ws "}}"')
    call = _rule_name(base, "call")
    rules.append(f'{call} ::= {_lit(json.dumps(spec.name))} ws "," ws '
                 f'{_lit(json.dumps(args_key))} ws ":" ws {args}')
    return call, rules


ROUTE_NONE = "none"


def compile_router_grammar(specs: list[ToolSpec]) -> str:
    """A grammar that admits exactly one tool name, or "none" (answer in prose)."""
    names = [s.name for s in specs] + [ROUTE_NONE]
    return "root ::= " + " | ".join(_lit(n) for n in names) + "\n"


def compile_grammar(specs: list[ToolSpec], allow_prose: bool = True,
                    call_format: str = "legacy") -> str:
    """Build a GBNF grammar that only admits valid tool calls (and optionally prose)."""
    if not specs:
        raise ValueError("need at least one ToolSpec")
    name_key, args_key = CALL_KEYS[call_format]
    calls, rules = [], []
    for s in specs:
        call, r = _tool_rules(s, args_key)
        calls.append(call)
        rules.extend(r)
    lines = [
        "root ::= prose? tool-call | prose" if allow_prose else "root ::= tool-call",
        f'tool-call ::= "{{" ws {_lit(json.dumps(name_key))} ws ":" ws ( {" | ".join(calls)} ) ws "}}"',
        *rules,
    ]
    if allow_prose:
        lines.append(PROSE_RULE)
    return "\n".join(lines) + "\n" + _PRIMITIVES.lstrip("\n")
