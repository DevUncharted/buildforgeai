class UnchartedException(Exception):
    """Base exception class for all Uncharted backend errors."""

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail


class AIParserError(UnchartedException):
    """Raised when the AI Parsing Layer fails to parse requirements or validate output."""


class InfeasibleRequestError(UnchartedException):
    """Raised when the requested floor plan dimensions are mathematically or legally impossible."""


class GeometryOverlapError(UnchartedException):
    """Raised when rooms or components overlap in the generated layout."""


class OptimizationSolverError(UnchartedException):
    """Raised when the MILP solver fails to find a valid solution under constraints."""


class TopologyValidationError(UnchartedException):
    """Raised when privacy, connectivity, or ventilation constraints are violated."""


class AIProviderError(UnchartedException):
    """Base exception for external AI provider failures (never contains secret values)."""

    def __init__(
        self,
        message: str,
        detail: str | None = None,
        *,
        provider: str = "unknown",
        error_code: str = "provider_error",
        status_code: int = 502,
        retryable: bool = False,
    ):
        super().__init__(message, detail)
        self.provider = provider
        self.error_code = error_code
        self.status_code = status_code
        self.retryable = retryable


class ProviderAuthError(AIProviderError):
    """Raised when an AI provider rejects the configured API key (401/403)."""

    def __init__(self, message: str, detail: str | None = None, *, provider: str = "unknown"):
        super().__init__(
            message,
            detail,
            provider=provider,
            error_code="invalid_api_key",
            status_code=401,
            retryable=False,
        )


class ProviderRateLimitError(AIProviderError):
    """Raised when an AI provider rate-limits requests (429)."""

    def __init__(self, message: str, detail: str | None = None, *, provider: str = "unknown"):
        super().__init__(
            message,
            detail,
            provider=provider,
            error_code="rate_limited",
            status_code=429,
            retryable=True,
        )


class ProviderTimeoutError(AIProviderError):
    """Raised when an AI provider request exceeds its configured timeout."""

    def __init__(self, message: str, detail: str | None = None, *, provider: str = "unknown"):
        super().__init__(
            message,
            detail,
            provider=provider,
            error_code="timeout",
            status_code=504,
            retryable=True,
        )


class EmbeddingProviderError(AIProviderError):
    """Raised when the embedding provider fails or returns invalid embedding dimensions."""


class DocumentProcessingError(UnchartedException):
    """Raised when an uploaded document cannot be parsed or chunked."""


class RetrievalError(UnchartedException):
    """Raised when required semantic document retrieval fails or cannot be completed."""
