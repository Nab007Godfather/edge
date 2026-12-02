"""Scripted stand-in for LLM so the agent/server/eval can be tested without a model."""
from __future__ import annotations

from typing import Iterator


class FakeLLM:
    """Returns pre-canned responses in order, streamed in 4-char chunks."""

    model_path = "fake"

    def __init__(self, script: list[str]):
        self.script = list(script)
        self.calls: list[dict] = []

    def _next(self, messages, grammar) -> str:
        self.calls.append({"messages": messages, "grammar": grammar})
        if not self.script:
            raise AssertionError("FakeLLM script exhausted")
        return self.script.pop(0)

    def chat(self, messages, grammar=None, max_tokens=512, temperature=0.0) -> str:
        return self._next(messages, grammar)

    def stream_chat(self, messages, grammar=None, max_tokens=512,
                    temperature=0.0) -> Iterator[str]:
        text = self._next(messages, grammar)
        for i in range(0, len(text), 4):
            yield text[i:i + 4]


class RoutingFakeLLM(FakeLLM):
    """Answers by looking up the latest user message: {prompt: [step1, step2, ...]}."""

    def __init__(self, routes: dict[str, list[str]], default: str = "OK."):
        super().__init__([])
        self.routes = {k: list(v) for k, v in routes.items()}
        self.default = default

    def _next(self, messages, grammar) -> str:
        self.calls.append({"messages": messages, "grammar": grammar})
        user = next(m["content"] for m in messages if m["role"] == "user")
        steps = self.routes.get(user)
        return steps.pop(0) if steps else self.default
