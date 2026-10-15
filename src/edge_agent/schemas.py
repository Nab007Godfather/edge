from typing import Any, Literal
from pydantic import BaseModel, Field

class ToolCall(BaseModel):
    """A single tool invocation emitted by the model."""
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)

class ToolResult(BaseModel):
    ok: bool
    output: Any | None = None
    error: str | None = None

class ToolSpec(BaseModel):
    """Static description of a tool for the prompt + grammar compiler."""
    name: str
    description: str
    params: dict[str, str]        # name -> type ("string"|"number"|"integer"|"boolean")
    required: list[str]

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None

class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[ToolCall] = []
