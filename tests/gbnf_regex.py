"""Test helper: translate a *non-recursive* GBNF grammar into a Python regex.

Lets CI check which strings the generated grammar accepts without llama.cpp
or a model vocabulary. Supports the subset compile_grammar emits: literals,
character classes, groups, alternation, rule references, ? * + {m,n}.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r'''
    (?P<ws>\s+)
  | (?P<lit>"(?:\\.|[^"\\])*")
  | (?P<cls>\[(?:\\.|[^\]\\])*\])
  | (?P<rep>\{\d+(?:,\d*)?\})
  | (?P<op>[()|?*+])
  | (?P<name>[a-zA-Z0-9-]+)
''', re.VERBOSE)

_ESC = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "[": "[", "]": "]"}


def _decode_literal(lit: str) -> str:
    s, out, i = lit[1:-1], [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            n = s[i + 1]
            if n == "x":
                out.append(chr(int(s[i + 2:i + 4], 16)))
                i += 4
                continue
            out.append(_ESC.get(n, n))
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _parse_rules(grammar: str) -> dict[str, str]:
    rules: dict[str, str] = {}
    current = None
    for line in grammar.splitlines():
        if "::=" in line and re.match(r"^\s*[a-zA-Z0-9-]+\s*::=", line):
            name, body = line.split("::=", 1)
            current = name.strip()
            rules[current] = body
        elif current and line.strip():
            rules[current] += " " + line
    return rules


def gbnf_to_regex(grammar: str, root: str = "root") -> str:
    rules = _parse_rules(grammar)
    cache: dict[str, str] = {}

    def compile_rule(name: str, stack: tuple[str, ...]) -> str:
        if name in stack:
            raise ValueError(f"recursive rule {name!r} not supported")
        if name not in cache:
            cache[name] = compile_body(rules[name], stack + (name,))
        return cache[name]

    def compile_body(body: str, stack: tuple[str, ...]) -> str:
        out = []
        for m in _TOKEN.finditer(body):
            kind, val = m.lastgroup, m.group()
            if kind == "ws":
                continue
            if kind == "lit":
                out.append(re.escape(_decode_literal(val)))
            elif kind == "cls":
                out.append(val)
            elif kind == "rep":
                out.append(val)
            elif kind == "op":
                out.append("(?:" if val == "(" else val)
            elif kind == "name":
                out.append(f"(?:{compile_rule(val, stack)})")
        return "".join(out)

    return compile_rule(root, ())


def grammar_accepts(grammar: str, text: str) -> bool:
    return re.fullmatch(gbnf_to_regex(grammar), text, flags=re.DOTALL) is not None
