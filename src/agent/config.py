"""Configuración centralizada, leída del entorno una sola vez y validada.

Ningún otro módulo debe llamar a ``os.getenv`` directamente: así los valores por
defecto viven en un único sitio y son testeables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Variables de entorno que NUNCA deben viajar al proceso que ejecuta código
#: generado por un LLM (ver :mod:`agent.sandbox`).
SECRET_ENV_PREFIXES = ("OPENAI", "ANTHROPIC", "AWS", "AZURE", "GOOGLE", "HF_", "GH_", "GITHUB")


def _get_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _get_bool(name: str, default: bool) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "y", "on", "si", "sí"}


@dataclass(frozen=True)
class Settings:
    """Ajustes efectivos de la aplicación."""

    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1:8b"

    # Límites de ingesta
    max_upload_mb: int = 50
    max_rows: int = 1_000_000
    max_columns: int = 512

    # Sandbox
    sandbox_timeout_s: int = 15
    sandbox_max_result_rows: int = 50_000
    sandbox_memory_mb: int = 2048
    sandbox_isolated: bool = True

    # Privacidad
    llm_sample_rows: int = 5
    llm_redact_pii: bool = True

    # Operación
    llm_timeout_s: int = 60
    cache_max_entries: int = 64
    log_level: str = "INFO"

    secret_env_prefixes: tuple[str, ...] = field(default=SECRET_ENV_PREFIXES, repr=False)

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Carga ``.env`` y devuelve los ajustes (memoizado por proceso)."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    return Settings(
        openai_api_key=(os.getenv("OPENAI_API_KEY") or "").strip(),
        openai_model=(os.getenv("OPENAI_MODEL") or "gpt-4.1-mini").strip(),
        openai_base_url=(os.getenv("OPENAI_BASE_URL") or "").strip(),
        ollama_base_url=(os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434/v1").strip(),
        ollama_model=(os.getenv("OLLAMA_MODEL") or "llama3.1:8b").strip(),
        max_upload_mb=_get_int("MAX_UPLOAD_MB", 50, minimum=1, maximum=2048),
        max_rows=_get_int("MAX_ROWS", 1_000_000, minimum=100, maximum=50_000_000),
        max_columns=_get_int("MAX_COLUMNS", 512, minimum=2, maximum=10_000),
        sandbox_timeout_s=_get_int("SANDBOX_TIMEOUT_S", 15, minimum=1, maximum=300),
        sandbox_max_result_rows=_get_int("SANDBOX_MAX_RESULT_ROWS", 50_000, minimum=10, maximum=1_000_000),
        sandbox_memory_mb=_get_int("SANDBOX_MEMORY_MB", 2048, minimum=128, maximum=65536),
        sandbox_isolated=_get_bool("SANDBOX_ISOLATED", True),
        llm_sample_rows=_get_int("LLM_SAMPLE_ROWS", 5, minimum=0, maximum=50),
        llm_redact_pii=_get_bool("LLM_REDACT_PII", True),
        llm_timeout_s=_get_int("LLM_TIMEOUT_S", 60, minimum=5, maximum=600),
        cache_max_entries=_get_int("CACHE_MAX_ENTRIES", 64, minimum=1, maximum=10_000),
        log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
    )
