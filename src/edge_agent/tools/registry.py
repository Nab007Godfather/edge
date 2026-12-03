"""Tool registry: holds specs + implementations and validates arguments.

Arguments are validated against a Pydantic model generated from each ToolSpec
before the implementation runs, so a bad call is rejected with a structured
`invalid_args` error instead of a Python TypeError deep inside the tool.
"""
from __future__ import annotations

from typing import Any, Callable, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from edge_agent.schemas import ToolResult, ToolSpec

_PY_TYPES: dict[str, Any] = {
    "string": str,
    "sql": str,       # a string; the grammar also forbids ending on an operator
    "list": list[Union[str, int, float]],   # flat JSON array of strings/numbers
    "integer": int,
    "number": float,
    "boolean": bool,
}


def _py_type(spec: ToolSpec, pname: str) -> Any:
    enum = spec.enum_values(pname)
    if enum:
        return Literal[tuple(enum)]  # type: ignore[valid-type]
    try:
        return _PY_TYPES[spec.params[pname]]
    except KeyError as e:
        raise ValueError(f"{spec.name}.{pname}: unsupported type {spec.params[pname]!r}") from e


def args_model(spec: ToolSpec) -> type[BaseModel]:
    unknown = set(spec.required) - set(spec.params)
    if unknown:
        raise ValueError(f"{spec.name}: required params not declared: {sorted(unknown)}")
    fields: dict[str, Any] = {}
    for pname in spec.params:
        t = _py_type(spec, pname)
        fields[pname] = (t, ...) if pname in spec.required else (Optional[t], None)
    return create_model(  # type: ignore[call-overload]
        f"{spec.name}_args",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def _format_validation_error(e: ValidationError) -> str:
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "arguments"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._impls: dict[str, Callable[..., ToolResult]] = {}
        self._models: dict[str, type[BaseModel]] = {}

    def register(self, spec: ToolSpec, impl: Callable[..., ToolResult]) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate tool {spec.name}")
        self._models[spec.name] = args_model(spec)
        self._specs[spec.name] = spec
        self._impls[spec.name] = impl

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def names(self) -> list[str]:
        return list(self._specs)

    def validate(self, name: str, args: dict) -> tuple[dict | None, ToolResult | None]:
        """Return (clean_args, None) on success or (None, error_result)."""
        if name not in self._impls:
            return None, ToolResult(ok=False, error=f"unknown tool: {name}",
                                    error_kind="unknown_tool")
        if not isinstance(args, dict):
            return None, ToolResult(ok=False, error="arguments must be an object",
                                    error_kind="invalid_args")
        try:
            parsed = self._models[name].model_validate(args)
        except ValidationError as e:
            return None, ToolResult(ok=False, error=f"invalid arguments: {_format_validation_error(e)}",
                                    error_kind="invalid_args")
        return {k: v for k, v in parsed.model_dump().items() if v is not None}, None

    def call(self, name: str, args: dict) -> ToolResult:
        clean, err = self.validate(name, args)
        if err is not None:
            return err
        try:
            res = self._impls[name](**clean)
        except Exception as e:  # tool bugs must never crash the agent loop
            return ToolResult(ok=False, error=f"tool error: {type(e).__name__}: {e}",
                              error_kind="tool_error")
        if not res.ok and res.error_kind is None:
            res.error_kind = "tool_error"
        return res
