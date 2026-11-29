"""Central configuration. All secrets come from environment variables / .env — never hard-coded."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "app" / "data"
KNOWLEDGE_DIR = BASE_DIR / "app" / "knowledge"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # LLM
    llm_provider: str = "gemini"  # gemini | mock
    gemini_api_key: SecretStr = SecretStr("")
    # comma-separated, tried in order (free-tier models first); see https://ai.google.dev/gemini-api/docs/models
    gemini_model: str = "gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-flash-latest"
    gemini_embed_model: str = "gemini-embedding-001"
    llm_timeout_s: float = 30.0

    # Routing
    ors_api_key: SecretStr = SecretStr("")
    routing_providers: str = "ors,osrm,offline"
    osrm_base_url: str = "https://router.project-osrm.org"
    http_timeout_s: float = 12.0

    # Weather
    weather_enabled: bool = True

    # RAG
    rag_backend: str = "auto"  # auto (vector if Gemini key, else bm25) | vector | chroma | bm25

    # API security
    api_keys: str = "change-me-dev-key"
    rate_limit_per_minute: int = 120
    cors_origins: str = "http://localhost:8501"

    # Storage
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'shipments.db').as_posix()}"

    # Telemetry
    otel_exporter_otlp_endpoint: str = ""
    telemetry_log_path: str = str(BASE_DIR / "logs" / "telemetry.jsonl")
    log_level: str = "INFO"

    # Planning defaults
    max_candidate_routes: int = Field(default=3, ge=1, le=5)

    @property
    def provider_list(self) -> list[str]:
        return [p.strip().lower() for p in self.routing_providers.split(",") if p.strip()]

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def use_gemini(self) -> bool:
        return self.llm_provider.lower() == "gemini" and bool(self.gemini_api_key.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
