from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from app.core.exceptions import (
    DocumentProcessingError,
    EmbeddingProviderError,
    InfeasibleRequestError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    RetrievalError,
)
from app.providers.gemini_provider import GeminiProvider
from app.providers.nvidia_embedding_provider import NvidiaEmbeddingProvider
from app.schemas.ai_requirements import (
    ParkingRequirement,
    RoomProgramSummary,
    StructuredBuildingRequirements,
)
from app.services.ai_router import AIRouter
from app.services.document_service import DocumentService, chunk_text
from app.services.embedding_service import EmbeddingService
from app.services.optimization.feasibility import verify_feasibility
from app.services.retrieval_service import RetrievalService
from app.services.vector_store import SQLiteVectorStore


def _make_mock_nvidia_transport(dim: int = 8, capture_payloads: list[dict] | None = None):
    """Create a deterministic mocked httpx transport for NVIDIA NIM /v1/embeddings."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if capture_payloads is not None:
            capture_payloads.append(body)

        inputs = body["input"]
        data = []
        for idx, item in enumerate(inputs):
            lower = str(item).lower()
            # Produce distinct unit-like vectors by keyword so semantic ranking is deterministic
            vec = [0.05] * dim
            if "ventilation" in lower or "window" in lower:
                vec[0] = 0.95
            if "setback" in lower or "road" in lower:
                vec[1] = 0.95
            if "parking" in lower or "garage" in lower:
                vec[2] = 0.95
            if "data:image/" in lower:
                vec[3] = 0.95
            data.append({"index": idx, "embedding": vec})

        return httpx.Response(200, json={"data": data, "model": body["model"]})

    return httpx.MockTransport(handler)


def test_gemini_structured_json_generation_and_milp_conversion():
    """Verify Gemini produces validated StructuredBuildingRequirements convertible to CompilerIntent."""
    structured = StructuredBuildingRequirements(
        building_type="residential",
        floors=2,
        plot_area_sqft=2000,
        rooms=RoomProgramSummary(bedrooms=3, bathrooms=2, kitchen=1, living=1),
        parking=ParkingRequirement(required=True, capacity=1),
        requirements=["sufficient ventilation"],
    )
    mock_client = Mock()
    mock_client.create.return_value = structured

    provider = GeminiProvider(
        api_key="AIzaFakeTestKey12345",
        model_name="gemini-2.5-flash",
        instructor_client=mock_client,
    )
    result = provider.generate_structured(
        "Design a two-storey residential building on a 2000 sq ft plot with three bedrooms, two bathrooms, a kitchen, parking for one car, and sufficient ventilation.",
        StructuredBuildingRequirements,
    )

    assert result.building_type == "residential"
    assert result.floors == 2
    assert result.plot_area_sqft == 2000
    assert result.rooms.bedrooms == 3
    assert result.rooms.bathrooms == 2
    assert result.parking.required is True
    assert result.parking.capacity == 1

    intent = result.to_compiler_intent()
    assert intent.floors == 2
    assert intent.plot_width > 0 and intent.plot_depth > 0
    assert len(intent.rooms) == 7  # 3 bed + 1 living + 1 kitchen + 2 bath

    # Verify MILP feasibility check runs deterministically on converted intent
    feasible, _ = verify_feasibility(
        intent,
        {"left": 3.0, "right": 3.0, "bottom": intent.front_road_setback, "top": 3.0},
    )
    assert feasible is True
    assert provider.get_status()["status"] == "connected"
    assert provider.get_status()["last_success_at"] is not None


def test_gemini_health_probe_and_invalid_api_key(monkeypatch):
    """Verify Gemini invalid API key is detected without retrying or leaking secret."""
    secret = "AIzaSecretLeakCheck999"

    class FakeModels:
        @staticmethod
        def get(model: str):
            raise RuntimeError(f"401 API_KEY_INVALID for key {secret}")

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr("app.providers.gemini_provider.genai.Client", lambda **kwargs: fake_client)

    provider = GeminiProvider(api_key=secret, model_name="gemini-2.5-flash")
    status = provider.health_check(probe=True)

    assert status["configured"] is True
    assert status["status"] == "unavailable"
    assert status["last_error"] is not None
    assert secret not in status["last_error"]
    assert "[REDACTED]" in status["last_error"]


def test_gemini_auth_error_does_not_retry():
    """Verify 401/403 from Gemini fails immediately with ProviderAuthError and zero retries."""
    mock_client = Mock()
    mock_client.create.side_effect = RuntimeError("403 PERMISSION_DENIED: invalid api key")
    sleeps = []

    provider = GeminiProvider(
        api_key="AIzaFakeKey",
        instructor_client=mock_client,
        max_retries=3,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(ProviderAuthError):
        provider.generate_structured("test prompt", StructuredBuildingRequirements)

    assert mock_client.create.call_count == 1
    assert sleeps == []


def test_gemini_rate_limit_retries_with_exponential_backoff():
    """Verify transient 429 errors retry with backoff and succeed on recovery."""
    structured = StructuredBuildingRequirements(floors=1, plot_width_ft=40.0, plot_depth_ft=40.0)
    mock_client = Mock()
    mock_client.create.side_effect = [
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        structured,
    ]
    sleeps = []

    provider = GeminiProvider(
        api_key="AIzaFakeKey",
        instructor_client=mock_client,
        max_retries=2,
        sleep_fn=sleeps.append,
    )
    out = provider.generate_structured("40x40 1bhk", StructuredBuildingRequirements)

    assert out.plot_width_ft == 40.0
    assert mock_client.create.call_count == 2
    assert len(sleeps) == 1


def test_nvidia_document_and_query_embeddings_and_image_format():
    """Verify NVIDIA Nemotron embedder sends correct input_type for documents, queries, and images."""
    captured: list[dict] = []
    client = httpx.Client(transport=_make_mock_nvidia_transport(dim=8, capture_payloads=captured))
    provider = NvidiaEmbeddingProvider(
        api_key="nvapi-test-key-1234",
        model_name="nvidia/nemotron-3.5-embed-1b",
        expected_dimension=8,
        http_client=client,
    )

    doc_vecs = provider.embed_documents(["Minimum ventilation area must be 10% of floor area."])
    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) == 8
    assert captured[0]["input_type"] == "passage"
    assert captured[0]["model"] == "nvidia/nemotron-3.5-embed-1b"

    query_vec = provider.embed_query("ventilation rules")
    assert len(query_vec) == 8
    assert captured[1]["input_type"] == "query"

    img_vecs = provider.embed_documents(["data:image/png;base64,iVBORw0KGgo="])
    assert len(img_vecs) == 1
    assert captured[2]["input_type"] == "passage"
    assert captured[2]["modality"] == "image"

    # Images are forbidden in query mode per NVIDIA Nemotron spec
    with pytest.raises(EmbeddingProviderError):
        provider.embed_inputs(["data:image/png;base64,iVBORw0KGgo="], input_type="query")


def test_nvidia_invalid_key_timeout_and_dimension_validation():
    """Verify NVIDIA invalid API key, timeout, and embedding dimension mismatch detection."""
    secret = "nvapi-secret-xyz987"
    auth_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(401, json={"detail": f"Unauthorized key {secret}"})
        )
    )
    sleeps = []
    auth_provider = NvidiaEmbeddingProvider(
        api_key=secret,
        expected_dimension=8,
        max_retries=2,
        http_client=auth_client,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(ProviderAuthError) as exc_info:
        auth_provider.embed_query("setback rule")
    assert secret not in str(exc_info.value.detail)
    assert sleeps == []  # Never retry auth errors

    def timeout_handler(req: httpx.Request):
        raise httpx.ReadTimeout("NVIDIA NIM request timed out", request=req)

    timeout_provider = NvidiaEmbeddingProvider(
        api_key=secret,
        expected_dimension=8,
        max_retries=1,
        http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(ProviderTimeoutError):
        timeout_provider.embed_query("setback rule")
    assert len(sleeps) == 1

    # Wrong embedding dimension should raise EmbeddingProviderError
    bad_dim_provider = NvidiaEmbeddingProvider(
        api_key=secret,
        expected_dimension=2048,
        http_client=httpx.Client(transport=_make_mock_nvidia_transport(dim=8)),
    )
    with pytest.raises(EmbeddingProviderError, match="dimension mismatch"):
        bad_dim_provider.embed_query("setback rule")


def test_nvidia_rate_limit_retries_with_backoff():
    """Verify NVIDIA 429 retries and recovers when transient limit clears."""
    attempts = {"count": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"detail": "Rate limit exceeded"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 8}]})

    sleeps = []
    provider = NvidiaEmbeddingProvider(
        api_key="nvapi-test-key",
        expected_dimension=8,
        max_retries=2,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=sleeps.append,
    )
    vec = provider.embed_query("parking requirement")
    assert len(vec) == 8
    assert attempts["count"] == 2
    assert len(sleeps) == 1


def test_vector_store_and_document_indexing_and_retrieval():
    """Verify chunking, document indexing, cosine search ranking, and deletion in SQLiteVectorStore."""
    captured: list[dict] = []
    nvidia = NvidiaEmbeddingProvider(
        api_key="nvapi-test-key",
        expected_dimension=8,
        http_client=httpx.Client(transport=_make_mock_nvidia_transport(dim=8, capture_payloads=captured)),
    )
    store = SQLiteVectorStore(":memory:")
    emb_service = EmbeddingService(nvidia)
    doc_service = DocumentService(store, emb_service, chunk_size=120, chunk_overlap=20)
    retrieval_service = RetrievalService(store, emb_service)

    doc1 = doc_service.ingest_document(
        filename="nbc_ventilation.txt",
        content_bytes=b"Cross ventilation and operable windows are mandatory in bedrooms and kitchens.",
        content_type="text/plain",
    )
    doc2 = doc_service.ingest_document(
        filename="municipal_setbacks.txt",
        content_bytes=b"Front road setback must be at least 5.0 ft for residential plots.",
        content_type="text/plain",
    )

    assert doc1.status == "indexed"
    assert doc1.embedding_dim == 8
    assert doc2.status == "indexed"
    assert len(doc_service.list_documents()) == 2

    search_res = retrieval_service.retrieve("sufficient ventilation window rules", top_k=2)
    assert search_res.retrieval_status == "ok"
    assert len(search_res.results) == 2
    assert search_res.results[0].filename == "nbc_ventilation.txt"

    deleted_chunks = doc_service.delete_document(doc1.document_id)
    assert deleted_chunks >= 1
    assert store.get_stats()["indexed_documents"] == 1


def test_end_to_end_rag_router_and_strict_failure_handling():
    """Verify AIRouter injects retrieved context into Gemini and fails explicitly when required retrieval fails."""
    store = SQLiteVectorStore(":memory:")
    nvidia = NvidiaEmbeddingProvider(
        api_key="nvapi-test-key",
        expected_dimension=8,
        http_client=httpx.Client(transport=_make_mock_nvidia_transport(dim=8)),
    )

    mock_gemini_client = Mock()
    mock_gemini_client.create.return_value = StructuredBuildingRequirements(
        building_type="residential",
        floors=2,
        plot_width_ft=40.0,
        plot_depth_ft=50.0,
        front_road_setback_ft=6.0,
        rooms=RoomProgramSummary(bedrooms=3, bathrooms=2, kitchen=1, living=1),
        parking=ParkingRequirement(required=True, capacity=1),
        requirements=["sufficient ventilation"],
    )
    gemini = GeminiProvider(api_key="AIzaTestKey", instructor_client=mock_gemini_client)

    router = AIRouter(gemini_provider=gemini, nvidia_provider=nvidia, vector_store=store)

    # 1. Ordinary prompt with empty vector store should NOT call NVIDIA embeddings
    bundle_no_rag = router.interpret_requirements(
        "Design a 2-storey house on a 40x50 plot with 3 bedrooms",
        use_rag=False,
    )
    assert bundle_no_rag.rag_context["status"] == "skipped"
    assert nvidia.get_status()["last_success_at"] is None

    # 2. Strict regulation mode on empty index MUST fail explicitly (no fabricated regulations)
    with pytest.raises(RetrievalError, match="no documents are indexed"):
        router.interpret_requirements(
            "Design a house following municipal setbacks",
            require_regulation_context=True,
        )

    # 3. Index a regulation document and run RAG-enabled interpretation
    router.document_service.ingest_document(
        filename="city_code.txt",
        content_bytes=b"Residential plots require 6 ft front road setback and cross ventilation.",
        content_type="text/plain",
    )
    bundle_rag = router.interpret_requirements(
        "Design a two-storey residential building on a 2000 sq ft plot with sufficient ventilation",
        use_rag=True,
    )
    assert bundle_rag.rag_context["status"] == "retrieved"
    assert "city_code.txt" in bundle_rag.rag_context["sources"]
    assert "city_code.txt" in bundle_rag.requirements.retrieval_sources

    # Ensure Gemini received the sourced context excerpt
    sent_messages = mock_gemini_client.create.call_args.kwargs["messages"]
    assert "SOURCED BUILDING REGULATION" in sent_messages[-1]["content"]
    assert "city_code.txt" in sent_messages[-1]["content"]


def test_chunk_text_and_unsupported_document_handling():
    """Verify boundary-aware chunking and DocumentProcessingError on empty/unsupported files."""
    long_text = " ".join(["Regulation clause about ventilation and setbacks."] * 40)
    chunks = chunk_text(long_text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)

    store = SQLiteVectorStore(":memory:")
    nvidia = NvidiaEmbeddingProvider(api_key="nvapi-test", expected_dimension=8)
    doc_service = DocumentService(store, EmbeddingService(nvidia))

    with pytest.raises(DocumentProcessingError, match="Unsupported file extension"):
        doc_service.ingest_document(filename="malware.exe", content_bytes=b"abc")
    with pytest.raises(DocumentProcessingError, match="empty"):
        doc_service.ingest_document(filename="empty.txt", content_bytes=b"")


def test_automatic_key_environment_failover_for_nvidia_and_gemini(monkeypatch):
    """Verify primary API key failure automatically shifts to backup API key environment."""
    # 1. NVIDIA key failover: primary returns 401/429, backup returns 200
    seen_auth_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        seen_auth_headers.append(auth)
        if auth == "Bearer nvapi-primary-bad":
            return httpx.Response(401, json={"detail": "Primary key expired"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.25] * 8}]})

    nvidia = NvidiaEmbeddingProvider(
        api_keys=["nvapi-primary-bad", "nvapi-backup-good"],
        expected_dimension=8,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    vec = nvidia.embed_query("setback rule")
    assert len(vec) == 8
    assert seen_auth_headers == ["Bearer nvapi-primary-bad", "Bearer nvapi-backup-good"]
    assert nvidia._api_key == "nvapi-backup-good"

    # 2. Gemini key failover: primary raises 429, backup succeeds
    created_keys: list[str] = []
    structured = StructuredBuildingRequirements(floors=2, plot_width_ft=40.0, plot_depth_ft=40.0)

    def fake_from_provider(*, model, api_key, http_options):
        created_keys.append(api_key)
        client = Mock()
        if api_key == "AIzaPrimaryExhausted":
            client.create.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
        else:
            client.create.return_value = structured
        return client

    monkeypatch.setattr("app.providers.gemini_provider.instructor.from_provider", fake_from_provider)
    gemini = GeminiProvider(
        api_keys=["AIzaPrimaryExhausted", "AIzaBackupHealthy"],
        max_retries=0,
    )
    out = gemini.generate_structured("2-storey 40x40 house", StructuredBuildingRequirements)
    assert out.floors == 2
    assert created_keys == ["AIzaPrimaryExhausted", "AIzaBackupHealthy"]
    assert gemini._api_key == "AIzaBackupHealthy"
