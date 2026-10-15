# tests/fake_model.py
from typing import Iterator
class FakeLLM:
    """Scripted model: returns pre-canned responses in order."""
    def __init__(self, script: list[str]):
        self.script = list(script)
        self.calls = 0
    def chat(self, messages, grammar=None, max_tokens=512, temperature=0.0) -> str:
        self.calls += 1
        return self.script.pop(0)
    def stream_chat(self, messages, grammar=None, max_tokens=512) -> Iterator[str]:
        text = self.script.pop(0)
        for i in range(0, len(text), 4):
            yield text[i:i+4]
