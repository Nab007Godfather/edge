"""Loader for the evaluation dataset."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class EvalItem(BaseModel):
    id: str
    prompt: str
    expected_tool: str | None
    expected_args: dict | None = None
    category: str = "simple"
    note: str | None = None


def load(path: str = "eval/dataset.jsonl") -> list[EvalItem]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"dataset not found: {p}")
    items: list[EvalItem] = []
    for i, line in enumerate(p.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            items.append(EvalItem(**json.loads(line)))
        except Exception as e:
            raise ValueError(f"bad line {i}: {e}") from e
    if not items:
        raise ValueError("dataset is empty")
    return items
