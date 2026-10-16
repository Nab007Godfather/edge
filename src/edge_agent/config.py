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
    n_threads: int | None = None  # None => os.cpu_count()
    use_grammar: bool = True
    max_tool_retries: int = 2
    temperature: float = 0.0
    max_tokens: int = 512
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
