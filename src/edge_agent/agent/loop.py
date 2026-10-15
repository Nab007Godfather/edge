import json, re
from typing import Iterator
from edge_agent.model.llm import LLM
from edge_agent.model.grammar import compile_grammar
from edge_agent.tools.registry import ToolRegistry
from edge_agent.schemas import ToolCall, ToolResult

TOOL_CALL_RE = re.compile(r'\{\s*"tool"\s*:.*?\}\s*$', re.DOTALL)

SYSTEM_PROMPT = """You are an edge agent. You may call tools.
To call a tool, reply with ONLY a JSON object like:
{"tool": "<name>", "arguments": {...}}
If no tool is needed, reply with plain prose.
Available tools:
{tools}
"""

def _tools_block(reg: ToolRegistry) -> str:
    lines = []
    for s in reg.specs():
        params = ", ".join(f"{k}:{v}" for k, v in s.params.items()) or "—"
        lines.append(f"- {s.name}({params}) — {s.description}")
    return "\n".join(lines)

class Agent:
    def __init__(self, llm: LLM, registry: ToolRegistry,
                 max_tool_retries: int = 2, use_grammar: bool = True):
        self.llm = llm
        self.reg = registry
        self.max_tool_retries = max_tool_retries
        self.use_grammar = use_grammar
        self.grammar = compile_grammar(registry.specs()) if use_grammar else None

    def _messages(self, history: list[dict]) -> list[dict]:
        sys = SYSTEM_PROMPT.format(tools=_tools_block(self.reg))
        return [{"role": "system", "content": sys}] + history

    def _try_parse_tool_call(self, text: str) -> ToolCall | None:
        text = text.strip()
        # Strip code fences if the model added them
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[-1] if "\n" in text else text
        m = TOOL_CALL_RE.search(text)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict) or "tool" not in obj:
            return None
        return ToolCall(tool=obj["tool"], arguments=obj.get("arguments", {}) or {})

    def step(self, user_message: str, history: list[dict] | None = None) -> dict:
        """One full turn: user -> (tool call)* -> final answer."""
        history = (history or []) + [{"role": "user", "content": user_message}]
        retries = 0
        trace: list[dict] = []

        while True:
            raw = self.llm.chat(self._messages(history), grammar=self.grammar)
            call = self._try_parse_tool_call(raw)

            if call is None:
                # No tool call: final answer
                return {"reply": raw, "trace": trace, "history": history + [
                    {"role": "assistant", "content": raw}]}

            result: ToolResult = self.reg.call(call.tool, call.arguments)
            trace.append({"tool_call": call.model_dump(),
                          "result": result.model_dump()})

            if not result.ok:
                retries += 1
                if retries > self.max_tool_retries:
                    return {
                        "reply": f"I couldn't complete that (last error: {result.error}).",
                        "trace": trace,
                        "history": history,
                    }

            history.append({"role": "assistant", "content": raw})
            history.append({"role": "tool", "content": json.dumps(result.model_dump())})

    def stream_step(self, user_message: str,
                    history: list[dict] | None = None) -> Iterator[dict]:
        """Streaming variant: first tool calls (non-streamed), then final answer streamed."""
        history = (history or []) + [{"role": "user", "content": user_message}]
        # Pre-tool phase: run non-streamed until we get a prose reply
        retries = 0
        while True:
            raw = self.llm.chat(self._messages(history), grammar=self.grammar)
            call = self._try_parse_tool_call(raw)
            if call is None:
                # Stream the final answer token-by-token
                for tok in self.llm.stream_chat(self._messages(history),
                                                grammar=self.grammar):
                    yield {"type": "token", "text": tok}
                yield {"type": "done"}
                return
            result = self.reg.call(call.tool, call.arguments)
            yield {"type": "tool_call", "tool": call.tool, "args": call.arguments}
            yield {"type": "tool_result", "ok": result.ok, "output": result.output,
                   "error": result.error}
            if not result.ok:
                retries += 1
                if retries > self.max_tool_retries:
                    yield {"type": "token", "text": f"Failed: {result.error}"}
                    yield {"type": "done"}
                    return
            history.append({"role": "assistant", "content": raw})
            history.append({"role": "tool",
                            "content": json.dumps(result.model_dump())})
