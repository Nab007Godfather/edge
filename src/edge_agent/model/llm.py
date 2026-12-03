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
                 n_threads: int | None = None, seed: int = 0,
                 lora_path: str | None = None):
        from llama_cpp import Llama  # imported only when a model is actually loaded

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"model not found: {model_path} (run scripts/download_models.sh)")
        if lora_path and not os.path.isfile(lora_path):
            raise FileNotFoundError(f"LoRA adapter not found: {lora_path} (see train/README.md)")
        self.n_threads = n_threads or default_threads()
        self.llm: Llama = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=self.n_threads,
            n_threads_batch=self.n_threads,
            seed=seed,
            lora_path=lora_path or None,   # GGUF LoRA adapter applied on top of the base
            verbose=False,
        )
        self.model_path = model_path
        self.lora_path = lora_path
        self._formatter = None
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

    # --- next-token scoring (probability router) ------------------------------
    def _format_prompt(self, messages: list[dict]) -> str:
        """Render messages with the GGUF's own chat template, as chat completion does."""
        if self._formatter is None:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            tok = lambda t: self.llm.detokenize([t], special=True).decode("utf-8", "ignore")
            self._formatter = Jinja2ChatFormatter(
                template=self.llm.metadata["tokenizer.chat_template"],
                bos_token=tok(self.llm.token_bos()), eos_token=tok(self.llm.token_eos()))
        return self._formatter(messages=messages).prompt

    def option_logprobs(self, messages: list[dict], options: list[str]) -> dict[str, float]:
        """Log-probability of each option's FIRST token as the assistant's next token.

        One forward pass over the prompt (the KV cache prefix shared with the
        previous call is reused), no sampling. Needs no logits_all: llama.cpp
        keeps the last position's logits after decode.
        """
        import llama_cpp
        import numpy as np

        toks = self.llm.tokenize(self._format_prompt(messages).encode("utf-8"),
                                 add_bos=False, special=True)
        cached = self.llm.input_ids[: self.llm.n_tokens]
        n = 0
        for a, b in zip(cached, toks):
            if a != b:
                break
            n += 1
        self.llm.n_tokens = min(n, len(toks) - 1)   # always re-run >= 1 token for fresh logits
        self.llm.eval(toks[self.llm.n_tokens:])
        logits = np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(self.llm.ctx, -1),
                                       shape=(self.llm.n_vocab(),)).astype(np.float64)
        logp = logits - (logits.max() + np.log(np.exp(logits - logits.max()).sum()))
        first = {o: self.llm.tokenize(o.encode("utf-8"), add_bos=False, special=False)[0]
                 for o in options}
        return {o: float(logp[t]) for o, t in first.items()}
