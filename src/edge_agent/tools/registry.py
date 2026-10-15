# tools/registry.py
from typing import Callable
from edge_agent.schemas import ToolSpec, ToolResult

class ToolRegistry:
    def __init__(self):
        self._specs: dict[str, ToolSpec] = {}
        self._impls: dict[str, Callable[..., ToolResult]] = {}

    def register(self, spec: ToolSpec, impl: Callable[..., ToolResult]):
        if spec.name in self._specs:
            raise ValueError(f"duplicate tool {spec.name}")
        self._specs[spec.name] = spec
        self._impls[spec.name] = impl

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def call(self, name: str, args: dict) -> ToolResult:
        if name not in self._impls:
            return ToolResult(ok=False, error=f"unknown tool: {name}")
        try:
            return self._impls[name](**args)
        except TypeError as e:
            return ToolResult(ok=False, error=f"bad arguments: {e}")
        except Exception as e:
            return ToolResult(ok=False, error=f"tool error: {e}")
