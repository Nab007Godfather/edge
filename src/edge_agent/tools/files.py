"""Sandboxed file I/O: every path is resolved inside a single workspace directory."""
from __future__ import annotations

import shutil
from pathlib import Path

MAX_READ_BYTES = 64 * 1024
MAX_WRITE_BYTES = 64 * 1024
SEED_DIR = Path(__file__).resolve().parent.parent / "data" / "workspace_seed"


class Workspace:
    def __init__(self, root: str | Path, seed: bool = True):
        self.root = Path(root).resolve()
        fresh = not self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        if seed and fresh and SEED_DIR.is_dir():
            for f in SEED_DIR.iterdir():
                if f.is_file():
                    shutil.copy2(f, self.root / f.name)

    def resolve(self, path: str) -> Path:
        p = (self.root / path.strip().lstrip("/\\")).resolve()
        if p != self.root and not p.is_relative_to(self.root):
            raise PermissionError(f"path escapes the workspace: {path!r}")
        return p

    def list(self, path: str = ".") -> list[str]:
        d = self.resolve(path)
        if not d.is_dir():
            raise FileNotFoundError(f"not a directory: {path}")
        return sorted(
            str(p.relative_to(self.root)).replace("\\", "/") + ("/" if p.is_dir() else "")
            for p in d.iterdir()
        )

    def read(self, path: str) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        if p.stat().st_size > MAX_READ_BYTES:
            raise ValueError(f"file larger than {MAX_READ_BYTES} bytes")
        return p.read_text(encoding="utf-8", errors="replace")

    def write(self, path: str, content: str, append: bool = False) -> dict:
        data = content.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            raise ValueError(f"content larger than {MAX_WRITE_BYTES} bytes")
        p = self.resolve(path)
        if p == self.root:
            raise ValueError("a file name is required")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "ab" if append else "wb") as f:
            f.write(data)
        return {"path": str(p.relative_to(self.root)).replace("\\", "/"),
                "bytes_written": len(data), "appended": append}
