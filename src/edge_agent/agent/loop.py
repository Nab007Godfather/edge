"""The agent loop: user -> (tool call -> tool result)* -> streamed final answer.

Each model step is generated exactly once, streamed. The first non-space
character decides how it is handled:
  "{" or "`"  -> buffered silently and parsed as a tool call,
  anything else -> prose, streamed to the caller token by token.
In grammar mode a prose lead-in may turn into a tool call at its first "{";
streaming stops there and the rest is parsed as the call.
"""
from __future__ import annotations

import json
import math
from typing import Any, Generator, Iterator, Protocol

from edge_agent.model.grammar import (CALL_KEYS, PROSE_ONLY_GRAMMAR, ROUTE_NONE,
                                      compile_grammar, compile_router_grammar)
from edge_agent.schemas import ToolCall, ToolResult
from edge_agent.tools.registry import ToolRegistry

_INTRO = "You are an on-device assistant for the user's company, with access to tools."

_LEGACY_FORMAT = """To call a tool, reply with ONLY a JSON object and nothing else:
{"tool": "<tool name>", "arguments": {<argument name>: <value>, ...}}
Call one tool at a time. After a tool result arrives, either call another tool
or answer the user in plain prose (no JSON, no braces)."""

_GUIDANCE = """You have no knowledge of this company and no live data. Get them from tools:
- This company's own rules and facts (anything that differs from one company
  to another, such as the dress code, parking rules, or who approves
  purchases): call search_docs.
- Current weather, database records, files, arithmetic and unit conversions:
  call the matching tool.
Example: "What is the dress code?" -> __DRESS_CODE_CALL__
General facts that are the same everywhere (how a protocol works, what a term
means, writing help) need no tool: answer those directly.

Only call a tool when it is needed. If the user is chatting or asking general
knowledge that is not about the company, answer directly in prose. If a
required argument is missing or unclear, ask the user for it in prose instead
of guessing."""

# Llama 3.2's documented JSON tool-calling prompt: the function definitions go
# in the (first) user message, and calls are {"name": ..., "parameters": ...}.
_NATIVE_TOOLS_PREAMBLE = (
    "Given the following functions, please respond with a JSON for a function call "
    "with its proper arguments that best answers the given prompt.\n\n"
    'Respond in the format {"name": function name, "parameters": dictionary of '
    "argument name and its value}. Do not use variables. If no function is needed, "
    "answer in plain text instead.\n\n"
)

# Worked examples (one per tool, one direct answer, one clarifying question).
# Deliberately disjoint from eval/dataset.jsonl and eval/test.jsonl
# (checked in tests/test_dataset.py).
FEW_SHOT: list[tuple[str, tuple[str, dict] | str]] = [
    ("Can I bring my dog to the office?", ("search_docs", {"query": "dogs in the office"})),
    ("Which employees work in Finance?",
     ("sql_query", {"query": "SELECT name FROM employees WHERE department = ?",
                    "params": ["Finance"]})),
    ("What's 48 * 12?", ("calculator", {"expression": "48*12"})),
    ("Open ideas.txt.", ("file_io", {"action": "read", "path": "ideas.txt"})),
    ("Is it windy in Karachi?", ("get_weather", {"city": "Karachi"})),
    ("How many grams are 3 ounces?",
     ("convert_units", {"value": 3, "from_unit": "oz", "to_unit": "g"})),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci."),
    ("Give me three synonyms for happy.", "Cheerful, joyful and content."),
    ("Convert it to kilometers.", "Which distance would you like me to convert?"),
    ("Divide it by four.", "Which number would you like me to divide by four?"),
    ("Call a taxi to the airport.",
     "I can't book rides. I can search company docs, query the database, do "
     "calculations, read and write files, check the weather and convert units."),
]

CALL_FORMATS = ("legacy", "native")
ROUTER_MODES = ("off", "generate", "prob")

INVALID_CALL_FEEDBACK = (
    "That was not a valid tool call. Reply with ONLY a JSON object like "
    "__CALL_SHAPE__, or answer in plain prose."
)
# In decision-only mode (eval) a prose reply is cut after this many chunks:
# enough to catch "Sure! {json}" preambles without generating a whole essay.
DECISION_PROSE_CAP = 64
FORCE_ANSWER_NOTE ="Tool budget exhausted. Answer the user now in plain prose using the results above."
# Router step (grammar mode). "generate": the model must emit one tool name or
# "none" and the reply is constrained to that choice. Measured on Llama 3.2 3B
# (120 items): fixed knowledge-base misses but over-called tools (no_tool
# 90% -> 35%) and cut task accuracy 50% -> 44%. "prob": score the same choice
# from next-token probabilities on the first step of a turn, and constrain the
# reply to a tool only when that tool wins with p >= router_threshold;
# otherwise the model decides as usual. It can add calls, never remove them.
ROUTER_NOTE = (
    "Before replying, decide what to do next. Reply with ONLY the name of the one "
    "tool to call, or none to reply to the user in plain prose. Choose none for "
    "chat, general knowledge that is the same everywhere, requests no tool can do, "
    "a required argument the user has not given, or when tool results above "
    "already answer the user."
)


def call_json(tool: str, args: dict, call_format: str = "legacy") -> str:
    name_key, args_key = CALL_KEYS[call_format]
    return json.dumps({name_key: tool, args_key: args}, ensure_ascii=False)


def few_shot_block(call_format: str) -> str:
    lines = ["Examples:"]
    for user, reply in FEW_SHOT:
        out = reply if isinstance(reply, str) else call_json(*reply, call_format)
        lines.append(f"User: {user}\nAssistant: {out}")
    return "\n".join(lines)


def tool_schema(spec) -> dict:
    """A ToolSpec as the JSON-schema function definition Llama 3.x expects."""
    props = {}
    for k, t in spec.params.items():
        enum = spec.enum_values(k)
        if enum:
            props[k] = {"type": "string", "enum": enum}
        elif t == "list":
            props[k] = {"type": "array", "items": {"type": ["string", "number"]}}
        else:
            props[k] = {"type": "string" if t == "sql" else t}
    return {"type": "function", "function": {
        "name": spec.name, "description": spec.description,
        "parameters": {"type": "object", "properties": props, "required": list(spec.required)}}}


def build_system_prompt(reg: ToolRegistry, call_format: str = "legacy",
                        few_shot: bool = False) -> str:
    guidance = _GUIDANCE.replace(
        "__DRESS_CODE_CALL__", call_json("search_docs", {"query": "dress code"}, call_format))
    parts = [_INTRO]
    if call_format == "legacy":
        parts.append(_LEGACY_FORMAT)
    parts.append(guidance)
    if few_shot:
        parts.append(few_shot_block(call_format))
    if call_format == "legacy":
        parts.append("Available tools (leave out optional arguments the user did not mention):\n"
                     + tools_block(reg))
    return "\n\n".join(parts) + "\n"


def native_tools_preamble(reg: ToolRegistry) -> str:
    return _NATIVE_TOOLS_PREAMBLE + "\n\n".join(
        json.dumps(tool_schema(s), indent=4) for s in reg.specs()) + "\n\n"


class ChatModel(Protocol):
    def stream_chat(self, messages: list[dict], grammar: str | None = None,
                    max_tokens: int = 512, temperature: float = 0.0) -> Iterator[str]: ...


def tools_block(reg: ToolRegistry) -> str:
    lines = []
    for s in reg.specs():
        params = []
        for k, t in s.params.items():
            t = "string" if t == "sql" else t.replace("enum:", "one of ")
            params.append(f"{k}: {t}" if k in s.required else f"{k} (optional): {t}")
        lines.append(f"- {s.name}({', '.join(params)}): {s.description}")
    return "\n".join(lines)


def _unescape_single_quotes(s: str) -> str:
    r"""Turn \' (invalid JSON, a common way to write SQL literals) into '.

    Only a backslash that is itself unescaped counts: in \\' the backslash is
    a literal and the quote is left as is.
    """
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            if s[i + 1] == "'":
                out.append("'")
            else:
                out.append(s[i:i + 2])
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def parse_tool_call(text: str, allow_preamble: bool = False) -> tuple[str, ToolCall | None]:
    """Classify a model step as ("tool", call), ("prose", None) or ("invalid", None).

    "invalid" means the model clearly attempted a tool call but the JSON was
    malformed or had the wrong shape.

    allow_preamble skips prose before the first "{" (grammar mode, where the
    lead-in is guaranteed brace-free). Without a grammar it stays off so the
    no-grammar baseline keeps scoring "Sure! {json}" as invalid.
    """
    s = text.strip()
    if allow_preamble and not s.startswith(("{", "`")) and "{" in s:
        s = s[s.index("{"):]
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.lower().startswith("json"):
            s = s[4:].strip()
    if not s.startswith("{"):
        attempted = '"tool"' in s or '"parameters"' in s
        return ("invalid", None) if attempted else ("prose", None)
    try:
        obj, _ = json.JSONDecoder().raw_decode(_unescape_single_quotes(s))
    except json.JSONDecodeError:
        return "invalid", None
    # Both call formats: {"tool", "arguments"} and Llama's {"name", "parameters"}.
    name = obj.get("tool", obj.get("name")) if isinstance(obj, dict) else None
    if not isinstance(name, str):
        return "invalid", None
    args = obj.get("arguments", obj.get("parameters", {}))
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return "invalid", None
    return "tool", ToolCall(tool=name, arguments=args)


class Agent:
    def __init__(self, llm: ChatModel, registry: ToolRegistry, *,
                 max_tool_retries: int = 2, max_steps: int = 4,
                 use_grammar: bool = True, router: str = "off",
                 router_threshold: float = 0.9, call_format: str = "legacy",
                 few_shot: bool = False, max_tokens: int = 512,
                 temperature: float = 0.0):
        if call_format not in CALL_FORMATS:
            raise ValueError(f"call_format must be one of {CALL_FORMATS}")
        if router not in ROUTER_MODES:
            raise ValueError(f"router must be one of {ROUTER_MODES}")
        self.llm = llm
        self.reg = registry
        self.max_tool_retries = max_tool_retries
        self.max_steps = max_steps
        self.use_grammar = use_grammar
        self.router = router if use_grammar else "off"   # routing needs constrained decoding
        self.router_threshold = router_threshold
        self.call_format = call_format
        self.few_shot = few_shot
        self.max_tokens = max_tokens
        self.temperature = temperature
        specs = registry.specs()
        self.grammar = compile_grammar(specs, call_format=call_format) if use_grammar else None
        self.router_grammar = (compile_router_grammar(specs) if self.router == "generate"
                               else None)
        self.tool_grammars = ({s.name: compile_grammar([s], allow_prose=False,
                                                       call_format=call_format)
                               for s in specs} if self.router != "off" else {})
        self.system_prompt = build_system_prompt(registry, call_format, few_shot)
        self.tools_preamble = native_tools_preamble(registry) if call_format == "native" else ""
        self.tool_role = "ipython" if call_format == "native" else "tool"
        self.invalid_feedback = INVALID_CALL_FEEDBACK.replace(
            "__CALL_SHAPE__", call_json("<name>", {"...": "..."}, call_format))

    @property
    def use_router(self) -> bool:
        return self.router != "off"

    def _messages(self, history: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": self.system_prompt}] + [dict(m) for m in history]
        if self.tools_preamble:   # native format: tool definitions lead the first user turn
            first = next((m for m in msgs if m["role"] == "user"), None)
            if first is not None:
                first["content"] = self.tools_preamble + first["content"]
        return msgs

    def _route(self, history: list[dict]) -> str | None:
        """Ask for the next action: a tool name, "none", or None if unrecognised."""
        msgs = self._messages(history) + [{"role": "system", "content": ROUTER_NOTE}]
        choice = "".join(self.llm.stream_chat(msgs, grammar=self.router_grammar,
                                              max_tokens=8, temperature=0.0)).strip()
        return choice if choice == ROUTE_NONE or choice in self.tool_grammars else None

    def _route_prob(self, history: list[dict]) -> dict | None:
        """Score the tool/none choice from next-token probabilities.

        Returns {"choice", "p", "override", "probs"}; None when the model can't
        score (no option_logprobs, or it failed) - the turn then runs as usual.
        """
        score = getattr(self.llm, "option_logprobs", None)
        if score is None:
            return None
        options = list(self.tool_grammars) + [ROUTE_NONE]
        msgs = self._messages(history) + [{"role": "system", "content": ROUTER_NOTE}]
        try:
            lp = score(msgs, options)
        except Exception:
            return None
        top = max(options, key=lambda o: lp[o])
        z = sum(math.exp(v) for v in lp.values())
        probs = {o: math.exp(lp[o]) / z for o in options}
        # Options sharing a first token get identical scores: never override on a tie.
        tied = any(o != top and lp[o] == lp[top] for o in options)
        override = top != ROUTE_NONE and not tied and probs[top] >= self.router_threshold
        return {"choice": top, "p": round(probs[top], 4), "override": override,
                "probs": {o: round(p, 4) for o, p in probs.items()}}

    def _generate(self, history: list[dict], grammar: str | None,
                  prose_cap: int | None = None) -> Generator[dict, None, tuple[str, bool]]:
        """Run one generation, yielding prose token events as they arrive.

        prose_cap stops a prose reply after that many chunks (decision-only mode).
        Returns (raw_text, streamed) where streamed says whether any of it was shown.
        """
        buf: list[str] = []
        mode: str | None = None
        n_prose = 0
        streamed = False
        for tok in self.llm.stream_chat(self._messages(history), grammar=grammar,
                                        max_tokens=self.max_tokens,
                                        temperature=self.temperature):
            buf.append(tok)
            if mode == "buffer":
                continue
            if mode is None:
                head = "".join(buf).lstrip()
                if not head:
                    continue
                if head[0] in "{`":
                    mode = "buffer"
                    continue
                mode, out = "prose", "".join(buf)
            else:
                n_prose += 1
                if prose_cap is not None and n_prose >= prose_cap:
                    break
                out = tok
            if self.use_grammar and "{" in out:
                # Grammar prose never contains "{": this is a lead-in turning
                # into a tool call. Show the text before it, buffer the rest.
                out, mode = out[:out.index("{")], "buffer"
            if out:
                streamed = True
                yield {"type": "token", "text": out}
        return "".join(buf), streamed

    def run(self, user_message: str, history: list[dict] | None = None,
            stop_after_tool: bool = False) -> Iterator[dict]:
        """Yield events: tool_call, tool_result, token, and finally done.

        stop_after_tool ends the turn right after the first tool executes and
        caps prose replies at DECISION_PROSE_CAP chunks (used by the eval
        harness, which scores only the first decision).
        """
        history = list(history or []) + [{"role": "user", "content": user_message}]
        trace: list[dict[str, Any]] = []
        attempts: list[str] = []      # per model step: "tool" | "prose" | "invalid"
        routes: list = []   # router decisions: names ("generate") or score dicts ("prob")
        retries = 0
        steps = 0
        last_call: tuple[str, str] | None = None
        force_prose = False

        while True:
            if force_prose:
                grammar = PROSE_ONLY_GRAMMAR if self.use_grammar else None
            elif self.router == "generate":
                route = self._route(history)
                routes.append(route)
                if route == ROUTE_NONE:
                    grammar = PROSE_ONLY_GRAMMAR
                else:   # the chosen tool's call only; unrecognised -> combined grammar
                    grammar = self.tool_grammars.get(route, self.grammar)
            elif self.router == "prob" and not attempts:   # first step of the turn only
                route = self._route_prob(history)
                routes.append(route)
                grammar = (self.tool_grammars[route["choice"]]
                           if route and route["override"] else self.grammar)
            else:
                grammar = self.grammar
            cap = DECISION_PROSE_CAP if stop_after_tool else None
            raw, streamed = yield from self._generate(history, grammar, cap)

            status, call = (("prose", None) if force_prose or grammar == PROSE_ONLY_GRAMMAR
                            else parse_tool_call(raw, allow_preamble=self.use_grammar))
            attempts.append(status)

            if status == "prose":
                reply = raw.strip()
                if not streamed and raw:
                    yield {"type": "token", "text": raw}
                history.append({"role": "assistant", "content": reply})
                yield {"type": "done", "reply": reply, "trace": trace,
                       "attempts": attempts, "routes": routes, "history": history}
                return

            if status == "invalid":
                retries += 1
                trace.append({"tool_call": None, "raw": raw[:500],
                              "result": ToolResult(ok=False, error="malformed tool call",
                                                   error_kind="invalid_args").model_dump()})
                if retries > self.max_tool_retries:
                    yield from self._fail(history, trace, attempts, "malformed tool call", routes)
                    return
                history.append({"role": "assistant", "content": raw})
                history.append({"role": "user", "content": self.invalid_feedback})
                continue

            assert call is not None
            result = self.reg.call(call.tool, call.arguments)
            steps += 1
            trace.append({"tool_call": call.model_dump(), "result": result.model_dump()})
            yield {"type": "tool_call", "tool": call.tool, "args": call.arguments}
            yield {"type": "tool_result", "ok": result.ok, "output": result.output,
                   "error": result.error}
            if stop_after_tool:
                yield {"type": "done", "reply": "", "trace": trace,
                       "attempts": attempts, "routes": routes, "history": history}
                return

            if not result.ok:
                retries += 1
                if retries > self.max_tool_retries:
                    yield from self._fail(history, trace, attempts, result.error, routes)
                    return

            history.append({"role": "assistant",
                            "content": call_json(call.tool, call.arguments, self.call_format)})
            history.append({"role": self.tool_role, "content": json.dumps(
                result.model_dump(exclude_none=True), ensure_ascii=False, default=str)})

            # Failed calls are bounded by max_tool_retries; successful ones by the
            # step budget and by a guard against repeating the exact same call.
            key = (call.tool, json.dumps(call.arguments, sort_keys=True, default=str))
            repeated = result.ok and key == last_call
            if steps >= self.max_steps or repeated:
                force_prose = True
                history.append({"role": "user", "content": FORCE_ANSWER_NOTE})
            last_call = key if result.ok else None

    def _fail(self, history, trace, attempts, error, routes=None) -> Iterator[dict]:
        reply = f"I couldn't complete that (last error: {error})."
        yield {"type": "token", "text": reply}
        yield {"type": "done", "reply": reply, "trace": trace, "attempts": attempts, "routes": routes or [],
               "history": history + [{"role": "assistant", "content": reply}]}

    def step(self, user_message: str, history: list[dict] | None = None,
             stop_after_tool: bool = False) -> dict:
        """Non-streaming turn. Returns {reply, trace, attempts, history}."""
        for ev in self.run(user_message, history, stop_after_tool=stop_after_tool):
            if ev["type"] == "done":
                return ev
        raise RuntimeError("agent ended without a done event")  # pragma: no cover

    # Backwards-compatible name for the streaming API.
    stream_step = run
