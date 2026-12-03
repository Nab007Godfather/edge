"""Runtime configuration loaded from env vars / .env.

All settings use the `EDGE_AGENT_` prefix, e.g. EDGE_AGENT_MODEL_PATH.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EDGE_AGENT_",
        env_file=".env",
        extra="ignore",
    )

    model_path: str = "models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    n_ctx: int = 4096
    n_threads: int | None = None  # None => physical cores (see LLM)
    seed: int = 0
    use_grammar: bool = True
    call_format: str = "legacy"   # legacy {tool, arguments} | native {name, parameters}
    few_shot: bool = False        # worked examples in the system prompt
    router: str = "off"           # off | generate (hurt accuracy) | prob
    router_threshold: float = 0.9 # prob router: min probability to force a tool
    lora_path: str | None = None  # GGUF LoRA adapter (see train/README.md)
    max_tool_retries: int = 2
    max_steps: int = 4            # max tool calls per user turn
    temperature: float = 0.0
    max_tokens: int = 512
    workspace_dir: str = "workspace"
    session_turns: int = 6        # past user turns kept per session
    max_sessions: int = 256
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
