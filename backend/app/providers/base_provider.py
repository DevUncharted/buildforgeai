from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Literal, TypeVar

from pydantic import BaseModel

from app.core.exceptions import AIProviderError

logger = logging.getLogger(__name__)

T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=BaseModel)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sanitize_error_message(message: str, secrets: Iterable[str | None] = ()) -> str:
    """Redact any configured secret values from error messages before logging or returning."""
    cleaned = message or "Unknown provider error"
    for secret in secrets:
        if secret and len(secret.strip()) >= 4:
            cleaned = cleaned.replace(secret.strip(), "[REDACTED]")
    return cleaned


@dataclass
class ProviderTelemetry:
    """Tracks live connection and request health for an AI provider."""

    status: Literal["connected", "degraded", "unavailable", "unconfigured"] = "unconfigured"
    last_success_at: str | None = None
    last_error: str | None = None
    last_latency_ms: float | None = None
    consecutive_failures: int = 0


def retry_with_backoff(
    operation: Callable[[], T],
    *,
    max_retries: int = 2,
    base_delay_sec: float = 0.5,
    max_delay_sec: float = 8.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """
    Execute a provider call with exponential backoff on retryable AIProviderError exceptions.
    Permanent failures (auth errors, schema errors, validation errors) fail immediately.
    """
    attempt = 0
    while True:
        try:
            return operation()
        except AIProviderError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            delay = min(max_delay_sec, base_delay_sec * (2**attempt))
            jitter = random.uniform(0.0, delay * 0.25)
            logger.warning(
                "Retryable error from %s (%s). Retrying in %.2fs (attempt %d/%d).",
                exc.provider,
                exc.error_code,
                delay + jitter,
                attempt + 1,
                max_retries,
            )
            sleep_fn(delay + jitter)
            attempt += 1


class BaseAIProvider(ABC):
    """Abstract base class for isolated AI provider implementations."""

    provider_name: str
    role: str

    def __init__(self, model_name: str, api_key: str | None = None) -> None:
        self.model_name = model_name
        self._api_key = api_key
        self.telemetry = ProviderTelemetry(
            status="connected" if self.is_configured() else "unconfigured"
        )

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when the provider has a valid non-placeholder API key."""

    @abstractmethod
    def health_check(self, probe: bool = False) -> dict[str, Any]:
        """Return provider configuration, health status, and telemetry."""

    def record_success(self, latency_ms: float) -> None:
        self.telemetry.status = "connected"
        self.telemetry.last_success_at = utc_now_iso()
        self.telemetry.last_error = None
        self.telemetry.last_latency_ms = round(latency_ms, 2)
        self.telemetry.consecutive_failures = 0

    def record_error(self, error_message: str, *, degraded: bool = False) -> None:
        sanitized = sanitize_error_message(error_message, [self._api_key])
        self.telemetry.last_error = sanitized
        self.telemetry.consecutive_failures += 1
        if not self.is_configured():
            self.telemetry.status = "unconfigured"
        elif degraded:
            self.telemetry.status = "degraded"
        else:
            self.telemetry.status = "unavailable"

    def get_status(self) -> dict[str, Any]:
        configured = self.is_configured()
        status = self.telemetry.status if configured else "unconfigured"
        health = "healthy" if status == "connected" else status
        return {
            "provider": self.provider_name,
            "role": self.role,
            "configured": configured,
            "status": status,
            "model": self.model_name,
            "health": health,
            "last_success_at": self.telemetry.last_success_at,
            "last_error": self.telemetry.last_error,
            "last_latency_ms": self.telemetry.last_latency_ms,
        }


class BaseLLMProvider(BaseAIProvider, ABC):
    """Abstract base class for reasoning & structured-output LLM providers."""

    role = "reasoning_and_structured_output"

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_model: type[ModelT],
        *,
        system_prompt: str = "",
        context_chunks: list[dict[str, Any]] | None = None,
        max_retries: int | None = None,
    ) -> ModelT:
        """Generate a validated Pydantic model instance from natural language."""


class BaseEmbeddingProvider(BaseAIProvider, ABC):
    """Abstract base class for dedicated embedding providers (not conversational)."""

    role = "embeddings_and_semantic_retrieval"

    @abstractmethod
    def embed_documents(
        self,
        inputs: list[str],
        *,
        modality: Literal["text", "image", "text_image"] | None = None,
    ) -> list[list[float]]:
        """Generate embedding vectors for documents/passages being indexed."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a search query."""
