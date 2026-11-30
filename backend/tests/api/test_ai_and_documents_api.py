from __future__ import annotations

import json
from unittest.mock import Mock

import httpx
import pytest

from app.api import dependencies
from app.providers.gemini_provider import GeminiProvider
from app.providers.nvidia_embedding_provider import NvidiaEmbeddingProvider
from app.schemas.ai_requirements import (
    ParkingRequirement,
    RoomProgramSummary,
    StructuredBuildingRequirements,
)
from app.services.ai_router import AIRouter
from app.services.vector_store import SQLiteVectorStore


@pytest.fixture
def isolated_ai_router():
    """Provide an isolated AIRouter backed by :memory: SQLite and mocked HTTP/Gemini clients."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        vectors = []
        for idx, item in enumerate(body["input"]):
            vec = [0.1] * 8
            if "ventilation" in str(item).lower():
                vec[0] = 0.99
            if "setback" in str(item).lower():
                vec[1] = 0.99
            vectors.append({"index": idx, "embedding": vec})
        return httpx.Response(200, json={"data": vectors, "model": body["model"]})

    mock_gemini_client = Mock()
    mock_gemini_client.create.return_value = StructuredBuildingRequirements(
        building_type="residential",
        floors=2,
        plot_area_sqft=2000,
        rooms=RoomProgramSummary(bedrooms=3, bathrooms=2, kitchen=1, living=1),
        parking=ParkingRequirement(required=True, capacity=1),
        requirements=["sufficient ventilation"],
    )

    gemini = GeminiProvider(api_key="AIzaMockApiKey", instructor_client=mock_gemini_client)
    nvidia = NvidiaEmbeddingProvider(
        api_key="nvapi-MockApiKey",
        expected_dimension=8,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    store = SQLiteVectorStore(":memory:")
    return AIRouter(gemini_provider=gemini, nvidia_provider=nvidia, vector_store=store)


def test_ai_status_and_document_lifecycle_endpoints(client, isolated_ai_router, monkeypatch):
    """Test /ai/status, /documents/upload, /documents, /ai/search, /ai/parse, and /documents/{id} DELETE."""
    from app.main import app

    app.dependency_overrides[dependencies.get_router_service] = lambda: isolated_ai_router
    monkeypatch.setattr("app.api.v1.endpoints.compile.get_ai_router", lambda: isolated_ai_router)
    try:
        # 1. Check AI status
        status_res = client.get("/api/v1/ai/status")
        assert status_res.status_code == 200
        status_data = status_res.json()
        assert status_data["gemini"]["configured"] is True
        assert status_data["nvidia_embedding"]["configured"] is True
        assert status_data["semantic_retrieval"]["indexed_documents"] == 0

        # 2. Upload & index document
        upload_res = client.post(
            "/api/v1/documents/upload",
            files={"file": ("nbc_guidelines.txt", b"Bedrooms require cross ventilation and 3 ft side setbacks.", "text/plain")},
            data={"category": "NBC"},
        )
        assert upload_res.status_code == 201
        doc_payload = upload_res.json()
        assert doc_payload["success"] is True
        doc_id = doc_payload["document"]["document_id"]
        assert doc_payload["document"]["status"] == "indexed"
        assert doc_payload["document"]["embedding_dim"] == 8

        # 3. List documents
        list_res = client.get("/api/v1/documents")
        assert list_res.status_code == 200
        assert list_res.json()["total"] == 1

        # 4. Semantic search
        search_res = client.post("/api/v1/ai/search", json={"query": "cross ventilation for bedrooms", "top_k": 3})
        assert search_res.status_code == 200
        search_data = search_res.json()
        assert search_data["retrieval_status"] == "ok"
        assert len(search_data["results"]) == 1
        assert search_data["results"][0]["filename"] == "nbc_guidelines.txt"

        # 5. Structured interpretation with RAG
        parse_res = client.post(
            "/api/v1/ai/parse",
            json={
                "prompt": "Design a two-storey residential building on a 2000 sq ft plot with three bedrooms, two bathrooms, a kitchen, parking for one car, and sufficient ventilation.",
                "use_rag": True,
            },
        )
        assert parse_res.status_code == 200
        parse_data = parse_res.json()
        assert parse_data["success"] is True
        assert parse_data["requirements"]["floors"] == 2
        assert parse_data["requirements"]["rooms"]["bedrooms"] == 3
        assert parse_data["rag_context"]["status"] == "retrieved"
        assert "nbc_guidelines.txt" in parse_data["rag_context"]["sources"]

        # 6. Delete document
        del_res = client.delete(f"/api/v1/documents/{doc_id}")
        assert del_res.status_code == 200
        assert del_res.json()["success"] is True

        list_after = client.get("/api/v1/documents")
        assert list_after.json()["total"] == 0
    finally:
        app.dependency_overrides.clear()


def test_compile_endpoint_rag_failure_when_required(client, isolated_ai_router, monkeypatch):
    """Verify /compile fails explicitly (503) when require_regulation_context=True and no docs are indexed."""
    from app.main import app

    app.dependency_overrides[dependencies.get_router_service] = lambda: isolated_ai_router
    monkeypatch.setattr("app.api.v1.endpoints.compile.get_ai_router", lambda: isolated_ai_router)
    try:
        res = client.post(
            "/api/v1/compile",
            json={
                "prompt": "Design a 2BHK on a 40x40 plot",
                "use_rag": True,
                "require_regulation_context": True,
            },
        )
        assert res.status_code == 503
        assert "no documents are indexed" in res.json()["message"].lower()
    finally:
        app.dependency_overrides.clear()


def test_compile_fast_track_with_rag_context(client, isolated_ai_router, monkeypatch):
    """Verify /compile fast-track path attaches sourced rag_context without breaking existing layout output."""
    from app.main import app

    app.dependency_overrides[dependencies.get_router_service] = lambda: isolated_ai_router
    monkeypatch.setattr("app.api.v1.endpoints.compile.get_ai_router", lambda: isolated_ai_router)
    try:
        upload_res = client.post(
            "/api/v1/documents/upload",
            files={"file": ("setbacks.txt", b"Front road setback minimum is 5.0 ft.", "text/plain")},
        )
        assert upload_res.status_code == 201

        compile_res = client.post(
            "/api/v1/compile",
            json={
                "prompt": "A G+0 house on a 30x40 ft plot with a front road setback of 5 ft. Design brief: 2BHK with ventilation",
                "use_rag": True,
            },
        )
        assert compile_res.status_code == 200
        data = compile_res.json()
        assert data["success"] is True
        assert data["rag_context"]["status"] == "retrieved"
        assert "setbacks.txt" in data["rag_context"]["sources"]
        assert "layout" in data
        assert "drawing_svg" in data
    finally:
        app.dependency_overrides.clear()
