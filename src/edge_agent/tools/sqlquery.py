"""Read-only SQL over an in-memory SQLite database seeded with demo data.

Read-only is enforced by SQLite itself (an authorizer that only permits
SELECT/READ/FUNCTION plus `PRAGMA query_only`), not by string matching.
"""
from __future__ import annotations

import sqlite3
import threading

MAX_ROWS = 50

_SCHEMA = """
CREATE TABLE employees (
    id INTEGER PRIMARY KEY, name TEXT, department TEXT, title TEXT,
    salary INTEGER, hire_date TEXT, city TEXT
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY, customer TEXT, product TEXT, quantity INTEGER,
    unit_price REAL, order_date TEXT, status TEXT
);
"""

_EMPLOYEES = [
    (1, "Alice Moreno", "Engineering", "Staff Engineer", 182000, "2019-03-11", "Berlin"),
    (2, "Bilal Khan", "Engineering", "Software Engineer", 128000, "2022-07-01", "Toronto"),
    (3, "Chen Wei", "Engineering", "Engineering Manager", 195000, "2018-09-24", "Singapore"),
    (4, "Dana Okafor", "Sales", "Account Executive", 96000, "2021-01-18", "Toronto"),
    (5, "Elena Petrova", "Sales", "Sales Director", 172000, "2017-05-02", "Berlin"),
    (6, "Farah Siddiqui", "Marketing", "Marketing Lead", 118000, "2020-11-09", "Singapore"),
    (7, "Gabe Lindqvist", "Marketing", "Content Strategist", 84000, "2023-02-13", "Berlin"),
    (8, "Hana Sato", "Engineering", "Software Engineer", 134000, "2021-06-28", "Singapore"),
    (9, "Ivan Horvat", "Finance", "Financial Analyst", 91000, "2022-03-07", "Toronto"),
    (10, "Jade Thompson", "Finance", "CFO", 240000, "2016-08-15", "Toronto"),
    (11, "Kofi Mensah", "Support", "Support Engineer", 76000, "2023-09-04", "Berlin"),
    (12, "Lena Fischer", "Support", "Support Manager", 99000, "2020-04-20", "Berlin"),
]

_ORDERS = [
    (1, "Acme Corp", "Edge Gateway", 4, 1299.0, "2026-09-03", "shipped"),
    (2, "Globex", "Sensor Kit", 25, 89.5, "2026-09-05", "shipped"),
    (3, "Initech", "Edge Gateway", 2, 1299.0, "2026-09-12", "cancelled"),
    (4, "Acme Corp", "Support Plan", 1, 4800.0, "2026-09-15", "shipped"),
    (5, "Umbrella", "Sensor Kit", 40, 89.5, "2026-09-21", "shipped"),
    (6, "Globex", "Edge Gateway", 6, 1299.0, "2026-10-02", "shipped"),
    (7, "Hooli", "Sensor Kit", 15, 89.5, "2026-10-04", "pending"),
    (8, "Initech", "Support Plan", 1, 4800.0, "2026-10-09", "shipped"),
    (9, "Acme Corp", "Sensor Kit", 30, 89.5, "2026-10-14", "shipped"),
    (10, "Stark Ind", "Edge Gateway", 10, 1249.0, "2026-10-19", "shipped"),
    (11, "Hooli", "Edge Gateway", 3, 1299.0, "2026-10-25", "pending"),
    (12, "Umbrella", "Support Plan", 2, 4800.0, "2026-10-30", "shipped"),
    (13, "Stark Ind", "Sensor Kit", 60, 84.0, "2026-11-03", "shipped"),
    (14, "Globex", "Support Plan", 1, 4800.0, "2026-11-06", "cancelled"),
    (15, "Acme Corp", "Edge Gateway", 5, 1299.0, "2026-11-11", "pending"),
    (16, "Wayne Ent", "Sensor Kit", 20, 89.5, "2026-11-14", "shipped"),
    (17, "Wayne Ent", "Edge Gateway", 8, 1249.0, "2026-11-18", "shipped"),
    (18, "Initech", "Sensor Kit", 12, 89.5, "2026-11-20", "pending"),
]

SCHEMA_SUMMARY = (
    "employees(id, name, department, title, salary, hire_date, city); "
    "orders(id, customer, product, quantity, unit_price, order_date, status)"
)

_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


class SQLDatabase:
    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?)", _EMPLOYEES)
        self._conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", _ORDERS)
        self._conn.commit()
        self._conn.execute("PRAGMA query_only = ON")
        self._conn.set_authorizer(_authorizer)
        self._lock = threading.Lock()

    def query(self, sql: str, params: list | None = None) -> dict:
        sql = sql.strip().rstrip(";").strip()
        if not sql:
            raise ValueError("empty query")
        if ";" in sql:
            raise ValueError("only a single statement is allowed")
        with self._lock:
            cur = self._conn.execute(sql, list(params or []))
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(MAX_ROWS + 1)
        truncated = len(rows) > MAX_ROWS
        return {"columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]],
                "truncated": truncated}
