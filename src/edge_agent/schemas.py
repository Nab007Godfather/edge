"""Pydantic models shared across the agent, tools, and server."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# Parameter types understood by the grammar compiler and argument validator.
# An enum is written as "enum:a|b|c".
ParamType = str

ErrorKind = Literal["unknown_tool", "invalid_args", "tool_error"]


class ToolCall(BaseModel):
    """A single tool invocation emitted by the model."""
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    ok: bool
    output: Any | None = None
    error: str | None = None
    error_kind: ErrorKind | None = None


class ToolSpec(BaseModel):
    """Static description of a tool for the prompt, grammar, and validator."""
    name: str
    description: str
    params: dict[str, ParamType]  # name -> "string"|"sql"|"integer"|"number"|"boolean"|"enum:a|b"
    required: list[str] = Field(default_factory=list)

    def enum_values(self, pname: str) -> list[str] | None:
        t = self.params[pname]
        return t.split(":", 1)[1].split("|") if t.startswith("enum:") else None


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
