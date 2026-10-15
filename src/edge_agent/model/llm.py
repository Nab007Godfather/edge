import os
from typing import Iterator
from llama_cpp import Llama

class LLM:
    def __init__(self, model_path: str, n_ctx: int = 4096, n_threads: int | None = None):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads or (os.cpu_count() or 4),
            verbose=False,
        )
        self.model_path = model_path

    def chat(self, messages: list[dict], grammar: str | None = None,
             max_tokens: int = 512, temperature: float = 0.0) -> str:
        out = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            grammar=grammar,   # None => unconstrained baseline
        )
        return out["choices"][0]["message"]["content"]

    def stream_chat(self, messages: list[dict], grammar: str | None = None,
                    max_tokens: int = 512) -> Iterator[str]:
        for chunk in self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=0.0,
            grammar=grammar, stream=True,
        ):
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                yield delta
