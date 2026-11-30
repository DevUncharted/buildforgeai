from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_BACKEND_ENV_FILE = _BACKEND_DIR / ".env"
_PLACEHOLDER_PREFIXES = ("your-", "replace-", "changeme", "sk-xxx", "nvapi-xxx")


def is_valid_configured_secret(value: str | None) -> bool:
    """Return True if a secret looks populated and is not an obvious placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


class Settings(BaseSettings):
    PROJECT_NAME: str = "Uncharted Plot-Map Backend"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Primary & Secondary API Key Environments (loaded from backend/.env, never hardcoded)
    GEMINI_API_KEY: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    GEMINI_API_KEY_BACKUP: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY_BACKUP", "GEMINI_API_KEY_2", "GOOGLE_API_KEY_BACKUP"),
    )
    NVIDIA_API_KEY: str | None = Field(
        default=None,
        validation_alias=AliasChoices("NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"),
    )
    NVIDIA_API_KEY_BACKUP: str | None = Field(
        default=None,
        validation_alias=AliasChoices("NVIDIA_API_KEY_BACKUP", "NVIDIA_API_KEY_2"),
    )

    # Model Configuration
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    NVIDIA_EMBEDDING_MODEL: str = "nvidia/nemotron-3.5-embed-1b"
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    # NVIDIA NIM Nemotron 3.5 Embed 1B expects "passage" for document indexing and "query" for search.
    NVIDIA_DOCUMENT_INPUT_TYPE: str = "passage"
    NVIDIA_EMBEDDING_DIMENSIONS: int | None = None
    NVIDIA_EXPECTED_EMBEDDING_DIM: int = 2048

    # Application Config
    ENVIRONMENT: str = "development"
    BACKEND_CORS_ORIGINS: list[str] = ["*", "http://localhost:5173", "https://plot-map-rho.vercel.app/"]

    # Solver Config
    SOLVER_TIMEOUT_SEC: int = 8

    # Provider Timeouts & Retries
    GEMINI_TIMEOUT_MS: int = 10_000
    GEMINI_MAX_RETRIES: int = 2
    NVIDIA_TIMEOUT_SEC: float = 30.0
    NVIDIA_MAX_RETRIES: int = 2

    # Vector Store & Document Chunking Config
    VECTOR_DB_PATH: str = str(_BACKEND_DIR / "data" / "buildforge_vectors.db")
    CHUNK_SIZE_CHARS: int = 1000
    CHUNK_OVERLAP_CHARS: int = 150
    MAX_UPLOAD_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB

    model_config = SettingsConfigDict(
        env_file=(str(_BACKEND_ENV_FILE), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_gemini_api_keys(self) -> list[str]:
        """Return ordered non-placeholder Gemini API keys (primary first, then backup)."""
        keys: list[str] = []
        for candidate in (self.GEMINI_API_KEY, self.GEMINI_API_KEY_BACKUP):
            if is_valid_configured_secret(candidate):
                cleaned = candidate.strip()  # type: ignore[union-attr]
                if cleaned not in keys:
                    keys.append(cleaned)
        return keys

    def get_nvidia_api_keys(self) -> list[str]:
        """Return ordered non-placeholder NVIDIA API keys (primary first, then backup)."""
        keys: list[str] = []
        for candidate in (self.NVIDIA_API_KEY, self.NVIDIA_API_KEY_BACKUP):
            if is_valid_configured_secret(candidate):
                cleaned = candidate.strip()  # type: ignore[union-attr]
                if cleaned not in keys:
                    keys.append(cleaned)
        return keys

    def validate_startup(self) -> dict[str, Any]:
        """Validate configuration at startup without exposing secret values."""
        warnings: list[str] = []
        errors: list[str] = []

        gemini_keys = self.get_gemini_api_keys()
        nvidia_keys = self.get_nvidia_api_keys()
        gemini_ok = len(gemini_keys) > 0
        nvidia_ok = len(nvidia_keys) > 0

        if not gemini_ok:
            warnings.append(
                "GEMINI_API_KEY is missing or placeholder; Gemini NLU will fall back to local rule-based parsing."
            )
        if not nvidia_ok:
            warnings.append(
                "NVIDIA_API_KEY is missing or placeholder; NVIDIA embedding and semantic RAG retrieval are disabled."
            )
        if self.GEMINI_TIMEOUT_MS <= 0:
            errors.append("GEMINI_TIMEOUT_MS must be positive.")
        if self.NVIDIA_TIMEOUT_SEC <= 0:
            errors.append("NVIDIA_TIMEOUT_SEC must be positive.")
        if self.CHUNK_SIZE_CHARS <= 0:
            errors.append("CHUNK_SIZE_CHARS must be positive.")
        if self.CHUNK_OVERLAP_CHARS < 0 or self.CHUNK_OVERLAP_CHARS >= self.CHUNK_SIZE_CHARS:
            errors.append("CHUNK_OVERLAP_CHARS must be >= 0 and < CHUNK_SIZE_CHARS.")
        if self.NVIDIA_EMBEDDING_DIMENSIONS is not None and not (128 <= self.NVIDIA_EMBEDDING_DIMENSIONS <= 2048):
            errors.append("NVIDIA_EMBEDDING_DIMENSIONS must be between 128 and 2048.")

        for w in warnings:
            logger.warning("[Config] %s", w)
        for err in errors:
            logger.error("[Config] %s", err)

        return {
            "valid": len(errors) == 0,
            "gemini_configured": gemini_ok,
            "gemini_key_environments": len(gemini_keys),
            "nvidia_configured": nvidia_ok,
            "nvidia_key_environments": len(nvidia_keys),
            "gemini_model": self.GEMINI_MODEL,
            "nvidia_embedding_model": self.NVIDIA_EMBEDDING_MODEL,
            "warnings": warnings,
            "errors": errors,
        }


# Instantiate settings
settings = Settings()
