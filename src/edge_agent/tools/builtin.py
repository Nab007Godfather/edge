"""The six built-in tools and the registry factory."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

from edge_agent.schemas import ToolResult, ToolSpec
from edge_agent.tools import calc, units, weather
from edge_agent.tools.files import Workspace
from edge_agent.tools.registry import ToolRegistry
from edge_agent.tools.retrieval import BM25Index, load_docs
from edge_agent.tools.sqlquery import SCHEMA_SUMMARY, SQLDatabase

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DOCS_PATH = DATA_DIR / "docs.jsonl"

TOOL_NAMES = ["search_docs", "sql_query", "calculator", "file_io", "get_weather", "convert_units"]


def _err(e: Exception) -> ToolResult:
    return ToolResult(ok=False, error=str(e), error_kind="tool_error")


class BuiltinTools:
    """Holds per-registry state (index, database, workspace) behind the tool functions."""

    def __init__(self, workspace_dir: str | Path, docs_path: str | Path = DOCS_PATH):
        self._workspace_dir = Path(workspace_dir)
        self._docs_path = Path(docs_path)

    @cached_property
    def index(self) -> BM25Index:
        return BM25Index(load_docs(self._docs_path))

    @cached_property
    def db(self) -> SQLDatabase:
        return SQLDatabase()

    @cached_property
    def workspace(self) -> Workspace:  # created lazily: importing tools has no side effects
        return Workspace(self._workspace_dir)

    # --- tools ---------------------------------------------------------------
    def search_docs(self, query: str, top_k: int = 3) -> ToolResult:
        top_k = max(1, min(int(top_k), 5))
        hits = self.index.search(query, top_k)
        return ToolResult(ok=True, output=[
            {"id": d.id, "title": d.title, "score": round(s, 3), "text": d.text}
            for d, s in hits
        ])

    def sql_query(self, query: str, params: list | None = None) -> ToolResult:
        try:
            return ToolResult(ok=True, output=self.db.query(query, params))
        except Exception as e:
            return _err(e)

    def calculator(self, expression: str) -> ToolResult:
        try:
            return ToolResult(ok=True, output=calc.evaluate(expression))
        except calc.CalcError as e:
            return _err(e)

    def file_io(self, action: str, path: str = ".", content: str | None = None) -> ToolResult:
        try:
            ws = self.workspace
            if action == "list":
                return ToolResult(ok=True, output=ws.list(path))
            if action == "read":
                return ToolResult(ok=True, output=ws.read(path))
            if action in ("write", "append"):
                if content is None:
                    return ToolResult(ok=False, error="'content' is required for write/append",
                                      error_kind="invalid_args")
                return ToolResult(ok=True, output=ws.write(path, content, append=action == "append"))
            return ToolResult(ok=False, error=f"unknown action {action!r}", error_kind="invalid_args")
        except Exception as e:
            return _err(e)

    def get_weather(self, city: str, units: str = "metric") -> ToolResult:
        try:
            return ToolResult(ok=True, output=weather.lookup(city, units))
        except LookupError as e:
            return _err(e)

    def convert_units(self, value: float, from_unit: str, to_unit: str) -> ToolResult:
        try:
            return ToolResult(ok=True, output=units.convert(value, from_unit, to_unit))
        except ValueError as e:
            return _err(e)


SPECS = [
    ToolSpec(
        name="search_docs",
        description="Search the company knowledge base (HR, IT, travel, engineering "
                    "policies) with BM25 keyword ranking.",
        params={"query": "string", "top_k": "integer"}, required=["query"]),
    ToolSpec(
        name="sql_query",
        description=f"Run one read-only SQLite SELECT. Tables: {SCHEMA_SUMMARY}. "
                    "Write each text or date value as a ? placeholder and list the "
                    "values in params, e.g. query \"SELECT name FROM employees WHERE "
                    "city = ?\" with params [\"Lisbon\"].",
        params={"query": "sql", "params": "list"}, required=["query"]),
    ToolSpec(
        name="calculator",
        description="Arithmetic on plain numbers, e.g. '(3+4)*2', '2**10', 'sqrt(16)'. "
                    "Quantities with units (km, kg, °F, cups...) go to convert_units.",
        params={"expression": "string"}, required=["expression"]),
    ToolSpec(
        name="file_io",
        description="List, read, write or append files in the user's sandboxed workspace.",
        params={"action": "enum:list|read|write|append", "path": "string", "content": "string"},
        required=["action"]),
    ToolSpec(
        name="get_weather",
        description="Get the current weather for a city.",
        params={"city": "string", "units": "enum:metric|imperial"}, required=["city"]),
    ToolSpec(
        name="convert_units",
        description="Convert a quantity from one unit to another (length, mass, volume, "
                    "time, speed, data size, temperature), e.g. 10 km to mi, 75 kg to lb, "
                    "100 F to C. Use it for every 'how many X is Y' unit question.",
        params={"value": "number", "from_unit": "string", "to_unit": "string"},
        required=["value", "from_unit", "to_unit"]),
]


def build_registry(workspace_dir: str | Path | None = None) -> ToolRegistry:
    if workspace_dir is None:
        from edge_agent.config import settings
        workspace_dir = settings.workspace_dir
    impl = BuiltinTools(workspace_dir)
    r = ToolRegistry()
    for spec in SPECS:
        r.register(spec, getattr(impl, spec.name))
    return r
