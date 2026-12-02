import pytest

from edge_agent.tools import calc, units
from edge_agent.tools.builtin import TOOL_NAMES


def test_six_tools_registered(registry):
    assert registry.names() == TOOL_NAMES
    assert len(TOOL_NAMES) == 6


# --- registry validation ------------------------------------------------------
def test_unknown_tool(registry):
    r = registry.call("nope", {})
    assert not r.ok and r.error_kind == "unknown_tool"


def test_missing_required_arg(registry):
    r = registry.call("convert_units", {"value": 1, "from_unit": "km"})
    assert not r.ok and r.error_kind == "invalid_args" and "to_unit" in r.error


def test_extra_arg_rejected(registry):
    r = registry.call("calculator", {"expression": "1", "foo": 2})
    assert not r.ok and r.error_kind == "invalid_args"


def test_wrong_type_rejected(registry):
    r = registry.call("convert_units", {"value": "abc", "from_unit": "km", "to_unit": "mi"})
    assert not r.ok and r.error_kind == "invalid_args"


def test_enum_rejected(registry):
    r = registry.call("file_io", {"action": "delete", "path": "x"})
    assert not r.ok and r.error_kind == "invalid_args"


# --- calculator -----------------------------------------------------------------
@pytest.mark.parametrize("expr,expected", [
    ("2+3*4", 14), ("(2+3)*4", 20), ("2^10", 1024), ("sqrt(16)", 4), ("7/2", 3.5),
    ("1,000*3", 3000), ("-5 + 2", -3), ("0.1+0.2", 0.3), ("15% 4", 3),
])
def test_calculator_ok(registry, expr, expected):
    r = registry.call("calculator", {"expression": expr})
    assert r.ok and r.output == pytest.approx(expected)


@pytest.mark.parametrize("expr", [
    "__import__('os')", "9**9**9**9", "1/0", "open('x')", "a+1", "().__class__", "2**99999",
])
def test_calculator_rejects(expr):
    with pytest.raises(calc.CalcError):
        calc.evaluate(expr)


# --- sql --------------------------------------------------------------------------
def test_sql_select(registry):
    r = registry.call("sql_query", {"query": "SELECT COUNT(*) FROM employees WHERE department='Engineering'"})
    assert r.ok and r.output["rows"] == [[4]]


@pytest.mark.parametrize("q", [
    "DELETE FROM employees", "DROP TABLE orders", "INSERT INTO orders(id) VALUES (99)",
    "UPDATE employees SET salary=0", "SELECT 1; DROP TABLE orders", "PRAGMA query_only=OFF",
    "ATTACH DATABASE 'x.db' AS x",
])
def test_sql_is_read_only(registry, q):
    r = registry.call("sql_query", {"query": q})
    assert not r.ok
    assert registry.call("sql_query", {"query": "SELECT COUNT(*) FROM orders"}).output["rows"] == [[18]]


# --- bm25 -------------------------------------------------------------------------
@pytest.mark.parametrize("query,doc", [
    ("how many vacation days do I get", "d01"), ("meal expense limit", "d02"),
    ("VPN not connecting", "d06"), ("parental leave weeks", "d08"),
    ("friday deploys", "d11"), ("business class flights", "d15"),
])
def test_bm25_ranking(registry, query, doc):
    r = registry.call("search_docs", {"query": query, "top_k": 3})
    assert r.ok and r.output[0]["id"] == doc


def test_bm25_no_match(registry):
    assert registry.call("search_docs", {"query": "zzzz qqqq"}).output == []


# --- file io ----------------------------------------------------------------------
def test_file_io_roundtrip(registry):
    assert "notes.txt" in registry.call("file_io", {"action": "list"}).output
    w = registry.call("file_io", {"action": "write", "path": "a/b.txt", "content": "hi"})
    assert w.ok and w.output["bytes_written"] == 2
    registry.call("file_io", {"action": "append", "path": "a/b.txt", "content": "!"})
    assert registry.call("file_io", {"action": "read", "path": "a/b.txt"}).output == "hi!"


@pytest.mark.parametrize("path", ["../escape.txt", "../../etc/passwd", "/../../x", "a/../../x"])
def test_file_io_sandbox(registry, path):
    r = registry.call("file_io", {"action": "write", "path": path, "content": "x"})
    assert not r.ok and "escapes" in r.error


def test_file_io_write_needs_content(registry):
    r = registry.call("file_io", {"action": "write", "path": "x.txt"})
    assert not r.ok


# --- weather & units --------------------------------------------------------------
def test_weather(registry):
    r = registry.call("get_weather", {"city": "tokyo", "units": "imperial"})
    assert r.ok and r.output["temperature_unit"] == "F"
    assert not registry.call("get_weather", {"city": "Atlantis"}).ok


@pytest.mark.parametrize("v,f,t,expected", [
    (10, "km", "miles", 6.213712), (100, "fahrenheit", "celsius", 37.777778),
    (1, "kg", "lbs", 2.204623), (0, "c", "k", 273.15), (2, "cups", "ml", 473.176473),
    (60, "mph", "km/h", 96.56064), (1, "GiB", "MB", 1073.741824),
])
def test_units(v, f, t, expected):
    assert units.convert(v, f, t)["result"] == pytest.approx(expected, rel=1e-6)


def test_units_dimension_mismatch(registry):
    r = registry.call("convert_units", {"value": 1, "from_unit": "kg", "to_unit": "km"})
    assert not r.ok and "cannot convert" in r.error
