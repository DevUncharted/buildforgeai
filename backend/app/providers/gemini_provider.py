from __future__ import annotations

import logging
import time
from typing import Any, Callable, Sequence, TypeVar

import instructor
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.core.config import is_valid_configured_secret, settings
from app.core.exceptions import (
    AIProviderError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.providers.base_provider import (
    BaseLLMProvider,
    retry_with_backoff,
    sanitize_error_message,
)

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


class GeminiProvider(BaseLLMProvider):
    """
    Isolated Google Gemini provider using google-genai and instructor for
    natural language understanding, reasoning, and strict JSON/Pydantic extraction.
    Supports automatic failover across configured primary and backup API key environments.
    """

    provider_name = "google_gemini"

    def __init__(
        self,
        api_key: str | None = None,
        api_keys: Sequence[str] | None = None,
        model_name: str | None = None,
        timeout_ms: int | None = None,
        max_retries: int | None = None,
        instructor_client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if api_keys is not None:
            resolved_keys = [k.strip() for k in api_keys if is_valid_configured_secret(k)]
        elif api_key is not None:
            resolved_keys = [api_key.strip()] if is_valid_configured_secret(api_key) else []
        else:
            resolved_keys = settings.get_gemini_api_keys()

        resolved_key = resolved_keys[0] if resolved_keys else api_key
        resolved_model = model_name or settings.GEMINI_MODEL
        self._api_keys = resolved_keys
        self._active_key_index = 0
        self.timeout_ms = timeout_ms if timeout_ms is not None else settings.GEMINI_TIMEOUT_MS
        self.max_retries = max_retries if max_retries is not None else settings.GEMINI_MAX_RETRIES
        self._instructor_client = instructor_client
        self._clients_by_key: dict[str, Any] = {}
        self._sleep_fn = sleep_fn
        super().__init__(model_name=resolved_model, api_key=resolved_key)

    def is_configured(self) -> bool:
        return self._instructor_client is not None or len(self._api_keys) > 0

    def _get_instructor_client_for_key(self, key: str | None) -> Any:
        if self._instructor_client is not None:
            return self._instructor_client
        if not key or not is_valid_configured_secret(key):
            raise ProviderAuthError(
                "Gemini API key is not configured.",
                detail="Set GEMINI_API_KEY in backend/.env.",
                provider=self.provider_name,
            )
        if key not in self._clients_by_key:
            self._clients_by_key[key] = instructor.from_provider(
                model=f"google/{self.model_name}",
                api_key=key,
                http_options=types.HttpOptions(timeout=self.timeout_ms),
            )
        return self._clients_by_key[key]

    def _classify_exception(self, exc: Exception) -> AIProviderError:
        if isinstance(exc, AIProviderError):
            return exc
        msg = sanitize_error_message(str(exc), self._api_keys + [self._api_key])
        lower = msg.lower()
        status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        exc_type = type(exc).__name__.lower()

        if (
            status_code in (401, 403)
            or "api_key_invalid" in lower
            or "api key not valid" in lower
            or "invalid api key" in lower
            or "permission_denied" in lower
            or "unauthenticated" in lower
            or "401" in lower
            or "403" in lower
        ):
            return ProviderAuthError(
                "Gemini rejected the configured API key.",
                detail=msg,
                provider=self.provider_name,
            )
        if status_code == 429 or "429" in lower or "resource_exhausted" in lower or "rate limit" in lower:
            return ProviderRateLimitError(
                "Gemini API rate limit or quota exceeded.",
                detail=msg,
                provider=self.provider_name,
            )
        if isinstance(exc, TimeoutError) or "timeout" in exc_type or "timeout" in lower or "deadline" in lower:
            return ProviderTimeoutError(
                f"Gemini request timed out after {self.timeout_ms} ms.",
                detail=msg,
                provider=self.provider_name,
            )
        if (
            isinstance(exc, OSError)
            or "connection" in exc_type
            or "remoteprotocol" in exc_type
            or "disconnected" in lower
            or "network" in lower
        ):
            return AIProviderError(
                "Network error communicating with Gemini API.",
                detail=msg,
                provider=self.provider_name,
                error_code="network_error",
                status_code=503,
                retryable=True,
            )
        return AIProviderError(
            "Gemini failed to produce valid structured output.",
            detail=msg,
            provider=self.provider_name,
            error_code="schema_or_api_error",
            status_code=422,
            retryable=False,
        )

    @staticmethod
    def format_context_block(context_chunks: list[dict[str, Any]] | None) -> str:
        """Format retrieved building documents as clearly delimited informational context."""
        if not context_chunks:
            return ""
        lines = [
            "SOURCED BUILDING REGULATION / GUIDELINE CONTEXT (informational reference only; "
            "do not fabricate rules beyond these excerpts and do not bypass MILP constraints):"
        ]
        for idx, chunk in enumerate(context_chunks, start=1):
            source = chunk.get("filename", "unknown_document")
            score = chunk.get("score")
            score_str = f" (similarity={score:.3f})" if isinstance(score, (int, float)) else ""
            content = str(chunk.get("content", "")).strip()
            lines.append(f"[{idx}] Source: {source}{score_str}\n{content}")
        return "\n\n".join(lines)

    def _ordered_key_indices(self) -> list[int]:
        if not self._api_keys:
            return [0]
        count = len(self._api_keys)
        return [(self._active_key_index + offset) % count for offset in range(count)]

    def generate_structured(
        self,
        prompt: str,
        response_model: type[ModelT],
        *,
        system_prompt: str = "",
        context_chunks: list[dict[str, Any]] | None = None,
        max_retries: int | None = None,
    ) -> ModelT:
        if not self.is_configured():
            raise ProviderAuthError(
                "Gemini API key is not configured.",
                detail="Set GEMINI_API_KEY in backend/.env.",
                provider=self.provider_name,
            )

        retries = self.max_retries if max_retries is None else max_retries
        context_block = self.format_context_block(context_chunks)
        user_content = f"{context_block}\n\nUser Prompt:\n{prompt}" if context_block else prompt

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})

        last_exc: AIProviderError | None = None
        for idx in self._ordered_key_indices():
            key = self._api_keys[idx] if self._api_keys else self._api_key
            client = self._get_instructor_client_for_key(key)

            def _invoke() -> ModelT:
                started = time.perf_counter()
                try:
                    result: ModelT = client.create(
                        model=self.model_name,
                        response_model=response_model,
                        max_retries=0,
                        strict=False,
                        messages=messages,
                    )
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    self.record_success(latency_ms)
                    return result
                except Exception as exc:  # noqa: BLE001
                    classified = self._classify_exception(exc)
                    self.record_error(
                        classified.detail or classified.message,
                        degraded=classified.retryable,
                    )
                    raise classified from exc

            try:
                out = retry_with_backoff(
                    _invoke,
                    max_retries=retries,
                    sleep_fn=self._sleep_fn,
                )
                self._active_key_index = idx
                self._api_key = key
                return out
            except AIProviderError as exc:
                last_exc = exc
                if len(self._api_keys) > 1 and exc.error_code in (
                    "invalid_api_key",
                    "rate_limited",
                    "timeout",
                    "network_error",
                ):
                    logger.warning(
                        "Gemini key environment #%d failed (%s); shifting to next configured key.",
                        idx + 1,
                        exc.error_code,
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def health_check(self, probe: bool = False) -> dict[str, Any]:
        if not self.is_configured():
            self.telemetry.status = "unconfigured"
            return self.get_status()

        if probe and self._api_keys:
            for idx in self._ordered_key_indices():
                key = self._api_keys[idx]
                started = time.perf_counter()
                try:
                    raw_client = genai.Client(
                        api_key=key,
                        http_options=types.HttpOptions(timeout=self.timeout_ms),
                    )
                    raw_client.models.get(model=self.model_name)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    self._active_key_index = idx
                    self._api_key = key
                    self.record_success(latency_ms)
                    break
                except Exception as exc:  # noqa: BLE001
                    classified = self._classify_exception(exc)
                    self.record_error(
                        classified.detail or classified.message,
                        degraded=classified.retryable,
                    )

        return self.get_status()
