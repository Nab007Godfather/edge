# eval/loader.py
import json
from pathlib import Path
from pydantic import BaseModel

class EvalItem(BaseModel):
    id: str
    prompt: str
    expected_tool: str | None
    expected_args: dict | None
    category: str
    note: str | None = None

def load(path: str = "eval/dataset.jsonl") -> list[EvalItem]:
    items = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line: continue
        items.append(EvalItem(**json.loads(line)))
    return items
