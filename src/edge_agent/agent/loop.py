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
from typing import Any, Generator, Iterator, Protocol

from edge_agent.model.grammar import (PROSE_ONLY_GRAMMAR, ROUTE_NONE, compile_grammar,
                                      compile_router_grammar)
from edge_agent.schemas import ToolCall, ToolResult
from edge_agent.tools.registry import ToolRegistry

SYSTEM_PROMPT = """You are an on-device assistant for the user's company, with access to tools.

To call a tool, reply with ONLY a JSON object and nothing else:
{"tool": "<tool name>", "arguments": {<argument name>: <value>, ...}}
Call one tool at a time. After a tool result arrives, either call another tool
or answer the user in plain prose (no JSON, no braces).

The knowledge base (search_docs) holds this company's own rules and facts:
anything whose answer differs from one company to another, such as the dress
code, parking rules, or who approves purchases.
You do not know these answers. If you are about to say you are not aware of a
company policy, ask the user which team they are in, or tell them to check the
knowledge base, call search_docs instead. Never say you searched unless you
called the tool.
Example: "What is the dress code?" -> {"tool": "search_docs", "arguments": {"query": "dress code"}}
General facts that are the same everywhere (how a protocol works, what a term
means, writing help) are not company questions: answer those directly.

Only call a tool when it is needed. If the user is chatting or asking general
knowledge that is not about the company, answer directly in prose. If a
required argument is missing or unclear, ask the user for it in prose instead
of guessing.

Available tools (arguments marked ? are optional):
__TOOLS__
"""

INVALID_CALL_FEEDBACK = (
    "That was not a valid tool call. Reply with ONLY a JSON object like "
    '{"tool": "<name>", "arguments": {...}}, or answer in plain prose.'
)
# In decision-only mode (eval) a prose reply is cut after this many chunks:
# enough to catch "Sure! {json}" preambles without generating a whole essay.
DECISION_PROSE_CAP = 64
FORCE_ANSWER_NOTE ="Tool budget exhausted. Answer the user now in plain prose using the results above."
# Optional router step (grammar mode, off by default): before each reply the model must name the one
# tool to call next, or "none". A free-form step lets a small model commit to
# prose with its first word ("I'm not aware of..."); a forced choice does not.
# Measured on Llama 3.2 3B (120 items): it fixed knowledge-base misses but
# over-called tools (no_tool 90% -> 35%) and cut task accuracy 50% -> 44%.
ROUTER_NOTE = (
    "Before replying, decide what to do next. Reply with ONLY the name of the one "
    "tool to call, or none to reply to the user in plain prose. Choose none for "
    "chat, general knowledge that is the same everywhere, requests no tool can do, "
    "a required argument the user has not given, or when tool results above "
    "already answer the user. Questions about this company's own rules or facts "
    "need search_docs."
)


class ChatModel(Protocol):
    def stream_chat(self, messages: list[dict], grammar: str | None = None,
                    max_tokens: int = 512, temperature: float = 0.0) -> Iterator[str]: ...


def tools_block(reg: ToolRegistry) -> str:
    lines = []
    for s in reg.specs():
        params = []
        for k, t in s.params.items():
            t = t.replace("enum:", "one of ")
            params.append(f"{k}: {t}" if k in s.required else f"{k}?: {t}")
        lines.append(f"- {s.name}({', '.join(params)}): {s.description}")
    return "\n".join(lines)


def _unescape_single_quotes(s: str) -> str:
    r"""Turn \' (invalid JSON, but what Llama emits for SQL literals) into '.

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
        return ("invalid", None) if '"tool"' in s else ("prose", None)
    try:
        obj, _ = json.JSONDecoder().raw_decode(_unescape_single_quotes(s))
    except json.JSONDecodeError:
        return "invalid", None
    if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str):
        return "invalid", None
    args = obj.get("arguments", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return "invalid", None
    return "tool", ToolCall(tool=obj["tool"], arguments=args)


class Agent:
    def __init__(self, llm: ChatModel, registry: ToolRegistry, *,
                 max_tool_retries: int = 2, max_steps: int = 4,
                 use_grammar: bool = True, use_router: bool = False,
                 max_tokens: int = 512, temperature: float = 0.0):
        self.llm = llm
        self.reg = registry
        self.max_tool_retries = max_tool_retries
        self.max_steps = max_steps
        self.use_grammar = use_grammar
        self.use_router = use_router and use_grammar   # routing needs constrained decoding
        self.max_tokens = max_tokens
        self.temperature = temperature
        specs = registry.specs()
        self.grammar = compile_grammar(specs) if use_grammar else None
        self.router_grammar = compile_router_grammar(specs) if self.use_router else None
        self.tool_grammars = ({s.name: compile_grammar([s], allow_prose=False) for s in specs}
                              if self.use_router else {})
        self.system_prompt = SYSTEM_PROMPT.replace("__TOOLS__", tools_block(registry))

    def _messages(self, history: list[dict]) -> list[dict]:
        return [{"role": "system", "content": self.system_prompt}] + history

    def _route(self, history: list[dict]) -> str | None:
        """Ask for the next action: a tool name, "none", or None if unrecognised."""
        msgs = self._messages(history) + [{"role": "system", "content": ROUTER_NOTE}]
        choice = "".join(self.llm.stream_chat(msgs, grammar=self.router_grammar,
                                              max_tokens=8, temperature=0.0)).strip()
        return choice if choice == ROUTE_NONE or choice in self.tool_grammars else None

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
        routes: list[str | None] = []  # router decisions, when the router is on
        retries = 0
        steps = 0
        last_call: tuple[str, str] | None = None
        force_prose = False

        while True:
            if force_prose:
                grammar = PROSE_ONLY_GRAMMAR if self.use_grammar else None
            elif self.use_router:
                route = self._route(history)
                routes.append(route)
                if route == ROUTE_NONE:
                    grammar = PROSE_ONLY_GRAMMAR
                else:   # the chosen tool's call only; unrecognised -> combined grammar
                    grammar = self.tool_grammars.get(route, self.grammar)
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
                history.append({"role": "user", "content": INVALID_CALL_FEEDBACK})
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
                            "content": json.dumps(call.model_dump(), ensure_ascii=False)})
            history.append({"role": "tool", "content": json.dumps(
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
