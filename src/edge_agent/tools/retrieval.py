"""Okapi BM25 retrieval over a small local document set (no dependencies)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_STOP = frozenset(
    "a an and are as at be by can do does for from how i in is it my of on or "
    "our the this to we what when where which who why will with you your".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in _STOP:
            continue
        # very light stemming: plural "s" (keeps "ss", short words, and numbers)
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss") and not t.isdigit():
            t = t[:-1]
        out.append(t)
    return out


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


class BM25Index:
    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75):
        if not docs:
            raise ValueError("BM25Index needs at least one document")
        self.docs = docs
        self.k1, self.b = k1, b
        # Title tokens are counted twice: a cheap field boost.
        self._tf = [Counter(tokenize(d.title) * 2 + tokenize(d.text)) for d in docs]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / len(self._len)
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[Doc, float]]:
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / self._avg)
            for t in q:
                f = tf.get(t)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scored.append((self.docs[i], s))
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return scored[:top_k]


def load_docs(path: Path) -> list[Doc]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            docs.append(Doc(id=d["id"], title=d["title"], text=d["text"]))
    return docs
