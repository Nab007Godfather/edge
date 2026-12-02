"""LLM wrapper around llama-cpp-python.

`llama_cpp` is imported lazily so this module can be imported (and typed against)
in environments without the package installed — e.g. CI, where unit tests use
FakeLLM instead of a real model.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from llama_cpp import Llama, LlamaGrammar  # type-checkers only


def default_threads() -> int:
    """Physical cores are usually fastest for llama.cpp decoding."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except ImportError:
        pass
    return max(1, (os.cpu_count() or 4) // 2)


class LLM:
    def __init__(self, model_path: str, n_ctx: int = 4096,
                 n_threads: int | None = None, seed: int = 0):
        from llama_cpp import Llama  # imported only when a model is actually loaded

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"model not found: {model_path} (run scripts/download_models.sh)")
        self.n_threads = n_threads or default_threads()
        self.llm: Llama = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=self.n_threads,
            n_threads_batch=self.n_threads,
            seed=seed,
            verbose=False,
        )
        self.model_path = model_path
        self._grammars: dict[str, LlamaGrammar] = {}

    def _grammar(self, gbnf: str | None) -> LlamaGrammar | None:
        """llama-cpp-python wants a LlamaGrammar object, not a GBNF string. Cache them."""
        if gbnf is None:
            return None
        g = self._grammars.get(gbnf)
        if g is None:
            from llama_cpp import LlamaGrammar
            g = self._grammars[gbnf] = LlamaGrammar.from_string(gbnf, verbose=False)
        return g

    def chat(self, messages: list[dict], grammar: str | None = None,
             max_tokens: int = 512, temperature: float = 0.0) -> str:
        out = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            grammar=self._grammar(grammar),
        )
        return out["choices"][0]["message"]["content"] or ""

    def stream_chat(self, messages: list[dict], grammar: str | None = None,
                    max_tokens: int = 512, temperature: float = 0.0) -> Iterator[str]:
        for chunk in self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=temperature,
            grammar=self._grammar(grammar), stream=True,
        ):
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                yield delta

    def tokenize(self, text: str, add_bos: bool = False) -> list[int]:
        return self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos, special=False)
