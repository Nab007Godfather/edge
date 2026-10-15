# tools/builtin.py
import datetime, re, threading
from edge_agent.schemas import ToolSpec, ToolResult
from edge_agent.tools.registry import ToolRegistry

_NOTES = [
    "Project deadline: 2026-05-01. Owner: Alice.",
    "Standup notes: API contract frozen. Q4 model is default.",
    "Buy milk and eggs on the way home.",
]

def get_time(tz: str = "UTC") -> ToolResult:
    now = datetime.datetime.now(datetime.timezone.utc)
    return ToolResult(ok=True, output=now.isoformat())

_SAFE = re.compile(r"^[\d\s\.\+\-\*/\(\)%]+$")
def calculator(expression: str) -> ToolResult:
    if not _SAFE.match(expression):
        return ToolResult(ok=False, error="expression contains disallowed characters")
    try:
        # eval on a whitelisted-charset string; safe enough for a demo
        return ToolResult(ok=True, output=eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return ToolResult(ok=False, error=f"eval failed: {e}")

def set_timer(seconds: int, label: str = "timer") -> ToolResult:
    if seconds <= 0 or seconds > 3600:
        return ToolResult(ok=False, error="seconds must be in (0, 3600]")
    # Non-blocking demo timer: fires after N seconds in a thread.
    threading.Timer(seconds, lambda: print(f"[timer] {label} fired")).start()
    return ToolResult(ok=True, output=f"timer '{label}' set for {seconds}s")

def search_notes(query: str, top_k: int = 3) -> ToolResult:
    q = query.lower()
    hits = [n for n in _NOTES if q in n.lower()][:top_k]
    return ToolResult(ok=True, output=hits)

def build_registry() -> ToolRegistry:
    r = ToolRegistry()
    r.register(ToolSpec(name="get_time", description="Return current UTC time.",
                        params={"tz": "string"}, required=[]), get_time)
    r.register(ToolSpec(name="calculator", description="Evaluate a basic arithmetic expression.",
                        params={"expression": "string"}, required=["expression"]), calculator)
    r.register(ToolSpec(name="set_timer", description="Set a timer for N seconds.",
                        params={"seconds": "integer", "label": "string"},
                        required=["seconds"]), set_timer)
    r.register(ToolSpec(name="search_notes", description="Search personal notes.",
                        params={"query": "string", "top_k": "integer"},
                        required=["query"]), search_notes)
    return r
