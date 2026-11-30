from __future__ import annotations

import base64
import logging
import math
import time
from typing import Any, Callable, Literal, Sequence

import httpx

from app.core.config import is_valid_configured_secret, settings
from app.core.exceptions import (
    AIProviderError,
    EmbeddingProviderError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.providers.base_provider import (
    BaseEmbeddingProvider,
    retry_with_backoff,
    sanitize_error_message,
)

logger = logging.getLogger(__name__)

_IMAGE_PREFIXES = ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/jpg;base64,", "<img ")


def is_image_input(item: str) -> bool:
    """Detect NVIDIA Nemotron documented image / text_image input strings."""
    stripped = item.strip().lower()
    return stripped.startswith(_IMAGE_PREFIXES) or "data:image/" in stripped


def encode_image_bytes_to_data_url(image_bytes: bytes, mime_type: str = "image/png") -> str:
    """Convert raw PNG/JPEG image bytes into a base64 data URL accepted by NVIDIA NIM."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


class NvidiaEmbeddingProvider(BaseEmbeddingProvider):
    """
    Isolated NVIDIA Nemotron 3.5 Embed 1B provider using NVIDIA NIM's /v1/embeddings endpoint.

    Strictly an embedding model (NOT conversational).
    Supports automatic failover across configured primary and backup NVIDIA API key environments.
    """

    provider_name = "nvidia_nemotron_embed"

    def __init__(
        self,
        api_key: str | None = None,
        api_keys: Sequence[str] | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
        document_input_type: str | None = None,
        dimensions: int | None = None,
        expected_dimension: int | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if api_keys is not None:
            resolved_keys = [k.strip() for k in api_keys if is_valid_configured_secret(k)]
        elif api_key is not None:
            resolved_keys = [api_key.strip()] if is_valid_configured_secret(api_key) else []
        else:
            resolved_keys = settings.get_nvidia_api_keys()

        resolved_key = resolved_keys[0] if resolved_keys else api_key
        resolved_model = model_name or settings.NVIDIA_EMBEDDING_MODEL
        self._api_keys = resolved_keys
        self._active_key_index = 0
        self.base_url = (base_url or settings.NVIDIA_BASE_URL).rstrip("/")
        self.timeout_sec = timeout_sec if timeout_sec is not None else settings.NVIDIA_TIMEOUT_SEC
        self.max_retries = max_retries if max_retries is not None else settings.NVIDIA_MAX_RETRIES
        self.document_input_type = document_input_type or settings.NVIDIA_DOCUMENT_INPUT_TYPE
        self.dimensions = dimensions if dimensions is not None else settings.NVIDIA_EMBEDDING_DIMENSIONS
        self.expected_dimension = (
            expected_dimension
            if expected_dimension is not None
            else (self.dimensions or settings.NVIDIA_EXPECTED_EMBEDDING_DIM)
        )
        self._http_client = http_client
        self._sleep_fn = sleep_fn
        super().__init__(model_name=resolved_model, api_key=resolved_key)

    def is_configured(self) -> bool:
        return len(self._api_keys) > 0

    @property
    def embeddings_url(self) -> str:
        return f"{self.base_url}/embeddings"

    def _ordered_key_indices(self) -> list[int]:
        if not self._api_keys:
            return []
        count = len(self._api_keys)
        return [(self._active_key_index + offset) % count for offset in range(count)]

    def _normalize_input_type(self, input_type: Literal["document", "passage", "query"], inputs: list[str]) -> str:
        if input_type in ("document", "passage"):
            return self.document_input_type
        if input_type == "query":
            if any(is_image_input(item) for item in inputs):
                raise EmbeddingProviderError(
                    "Image inputs cannot be embedded with input_type='query'; use 'document'/'passage'.",
                    provider=self.provider_name,
                    error_code="invalid_input_type",
                    status_code=400,
                    retryable=False,
                )
            return "query"
        raise EmbeddingProviderError(
            f"Unsupported input_type '{input_type}'. Expected 'document', 'passage', or 'query'.",
            provider=self.provider_name,
            error_code="invalid_input_type",
            status_code=400,
            retryable=False,
        )

    @staticmethod
    def _infer_modality(
        inputs: list[str],
        explicit_modality: Literal["text", "image", "text_image"] | None,
    ) -> str | None:
        if explicit_modality is not None:
            return explicit_modality
        has_images = any(is_image_input(item) for item in inputs)
        if not has_images:
            return None
        has_plain_text = any(not is_image_input(item) for item in inputs)
        return "text_image" if has_plain_text else "image"

    def _validate_embeddings(self, data: Any, expected_count: int) -> list[list[float]]:
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise EmbeddingProviderError(
                "NVIDIA embedding response is missing 'data' vector list.",
                provider=self.provider_name,
                error_code="invalid_response",
                status_code=502,
                retryable=False,
            )

        items = sorted(data["data"], key=lambda item: item.get("index", 0))
        if len(items) != expected_count:
            raise EmbeddingProviderError(
                f"Expected {expected_count} embedding vectors from NVIDIA NIM, received {len(items)}.",
                provider=self.provider_name,
                error_code="vector_count_mismatch",
                status_code=502,
                retryable=False,
            )

        vectors: list[list[float]] = []
        batch_dim: int | None = None
        for idx, item in enumerate(items):
            vec = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vec, list) or len(vec) == 0:
                raise EmbeddingProviderError(
                    f"Embedding vector at index {idx} is empty or invalid.",
                    provider=self.provider_name,
                    error_code="invalid_embedding",
                    status_code=502,
                    retryable=False,
                )
            float_vec: list[float] = []
            for v in vec:
                fv = float(v)
                if not math.isfinite(fv):
                    raise EmbeddingProviderError(
                        f"Embedding vector at index {idx} contains non-finite values.",
                        provider=self.provider_name,
                        error_code="invalid_embedding",
                        status_code=502,
                        retryable=False,
                    )
                float_vec.append(fv)

            if batch_dim is None:
                batch_dim = len(float_vec)
            elif len(float_vec) != batch_dim:
                raise EmbeddingProviderError(
                    f"Inconsistent embedding dimensions in batch: {batch_dim} vs {len(float_vec)}.",
                    provider=self.provider_name,
                    error_code="dimension_mismatch",
                    status_code=502,
                    retryable=False,
                )

            if self.expected_dimension and len(float_vec) != self.expected_dimension:
                raise EmbeddingProviderError(
                    f"Embedding dimension mismatch: expected {self.expected_dimension}, got {len(float_vec)}.",
                    provider=self.provider_name,
                    error_code="dimension_mismatch",
                    status_code=502,
                    retryable=False,
                )
            vectors.append(float_vec)

        return vectors

    def _raise_for_http_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        body_text = ""
        try:
            body_json = response.json()
            body_text = (
                body_json.get("detail")
                or body_json.get("message")
                or (body_json.get("error", {}).get("message") if isinstance(body_json.get("error"), dict) else None)
                or response.text
            )
        except Exception:  # noqa: BLE001
            body_text = response.text

        detail = sanitize_error_message(str(body_text)[:500], self._api_keys + [self._api_key])

        if response.status_code in (401, 403):
            raise ProviderAuthError(
                "NVIDIA API key is invalid or unauthorized.",
                detail=detail,
                provider=self.provider_name,
            )
        if response.status_code == 429:
            raise ProviderRateLimitError(
                "NVIDIA Embedding API rate limit exceeded.",
                detail=detail,
                provider=self.provider_name,
            )
        if response.status_code >= 500:
            raise EmbeddingProviderError(
                f"NVIDIA Embedding service returned server error ({response.status_code}).",
                detail=detail,
                provider=self.provider_name,
                error_code="server_error",
                status_code=503,
                retryable=True,
            )
        raise EmbeddingProviderError(
            f"NVIDIA Embedding request rejected ({response.status_code}).",
            detail=detail,
            provider=self.provider_name,
            error_code="bad_request",
            status_code=response.status_code,
            retryable=False,
        )

    def embed_inputs(
        self,
        inputs: list[str],
        *,
        input_type: Literal["document", "passage", "query"] = "document",
        modality: Literal["text", "image", "text_image"] | None = None,
    ) -> list[list[float]]:
        """Call NVIDIA NIM /v1/embeddings with strict validation, backoff, and automatic key failover."""
        if not inputs:
            return []
        if not self.is_configured():
            raise ProviderAuthError(
                "NVIDIA API key is not configured.",
                detail="Set NVIDIA_API_KEY in backend/.env.",
                provider=self.provider_name,
            )

        nim_input_type = self._normalize_input_type(input_type, inputs)
        resolved_modality = self._infer_modality(inputs, modality)

        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": inputs,
            "input_type": nim_input_type,
            "encoding_format": "float",
            "truncate": "END",
        }
        if resolved_modality is not None:
            payload["modality"] = resolved_modality
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions

        last_exc: Exception | None = None
        for idx in self._ordered_key_indices():
            key = self._api_keys[idx]
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }

            def _invoke() -> list[list[float]]:
                started = time.perf_counter()
                try:
                    if self._http_client is not None:
                        response = self._http_client.post(
                            self.embeddings_url,
                            headers=headers,
                            json=payload,
                            timeout=self.timeout_sec,
                        )
                    else:
                        with httpx.Client(timeout=self.timeout_sec) as client:
                            response = client.post(
                                self.embeddings_url,
                                headers=headers,
                                json=payload,
                            )
                    self._raise_for_http_status(response)
                    vectors = self._validate_embeddings(response.json(), expected_count=len(inputs))
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    self.record_success(latency_ms)
                    return vectors
                except EmbeddingProviderError as exc:
                    self.record_error(exc.detail or exc.message, degraded=exc.retryable)
                    raise
                except ProviderAuthError as exc:
                    self.record_error(exc.detail or exc.message, degraded=False)
                    raise
                except ProviderRateLimitError as exc:
                    self.record_error(exc.detail or exc.message, degraded=True)
                    raise
                except httpx.TimeoutException as exc:
                    timeout_err: AIProviderError = ProviderTimeoutError(
                        f"NVIDIA Embedding API timed out after {self.timeout_sec}s.",
                        detail=sanitize_error_message(str(exc), self._api_keys + [self._api_key]),
                        provider=self.provider_name,
                    )
                    self.record_error(timeout_err.detail or timeout_err.message, degraded=True)
                    raise timeout_err from exc
                except httpx.RequestError as exc:
                    net_err: AIProviderError = EmbeddingProviderError(
                        "Network error communicating with NVIDIA Embedding API.",
                        detail=sanitize_error_message(str(exc), self._api_keys + [self._api_key]),
                        provider=self.provider_name,
                        error_code="network_error",
                        status_code=503,
                        retryable=True,
                    )
                    self.record_error(net_err.detail or net_err.message, degraded=True)
                    raise net_err from exc

            try:
                vectors = retry_with_backoff(
                    _invoke,
                    max_retries=self.max_retries,
                    sleep_fn=self._sleep_fn,
                )
                self._active_key_index = idx
                self._api_key = key
                return vectors
            except (ProviderAuthError, ProviderRateLimitError, ProviderTimeoutError) as exc:
                last_exc = exc
                if len(self._api_keys) > 1:
                    logger.warning(
                        "NVIDIA key environment #%d failed (%s); shifting to next configured key.",
                        idx + 1,
                        exc.error_code,
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def embed_documents(
        self,
        inputs: list[str],
        *,
        modality: Literal["text", "image", "text_image"] | None = None,
    ) -> list[list[float]]:
        """Embed document chunks/images for vector indexing."""
        return self.embed_inputs(inputs, input_type="document", modality=modality)

    def embed_query(self, query: str) -> list[float]:
        """Embed a user search query using input_type='query'."""
        if not query or not query.strip():
            raise EmbeddingProviderError(
                "Query text cannot be empty.",
                provider=self.provider_name,
                error_code="empty_query",
                status_code=400,
                retryable=False,
            )
        vectors = self.embed_inputs([query], input_type="query", modality="text")
        return vectors[0]

    def health_check(self, probe: bool = False) -> dict[str, Any]:
        if not self.is_configured():
            self.telemetry.status = "unconfigured"
            return self.get_status()

        if probe:
            try:
                self.embed_query("BuildForge AI embedding service health check")
            except Exception as exc:  # noqa: BLE001
                logger.warning("NVIDIA embedding health probe failed: %s", exc)

        return self.get_status()
