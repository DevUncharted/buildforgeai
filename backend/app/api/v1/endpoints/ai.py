from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_router_service
from app.schemas.documents import (
    AIStatusResponse,
    InterpretRequest,
    InterpretResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from app.services.ai_router import AIRouter

router = APIRouter()


@router.get("/status", response_model=AIStatusResponse, status_code=200)
def get_ai_status(
    probe: bool = Query(default=False, description="Run live provider health probes if true."),
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> AIStatusResponse:
    """Return connection status, configured models, telemetry, and semantic retrieval readiness."""
    return ai_router.get_status(probe=probe)


@router.get("/health", response_model=AIStatusResponse, status_code=200)
def check_ai_health(
    probe: bool = Query(default=True, description="Run live API connectivity checks for configured providers."),
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> AIStatusResponse:
    """Active health check endpoint for Gemini and NVIDIA Embedding providers."""
    return ai_router.get_status(probe=probe)


@router.post("/parse", response_model=InterpretResponse, status_code=200)
def interpret_building_prompt(
    request: InterpretRequest,
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> InterpretResponse:
    """
    Convert a natural-language building prompt into validated structured requirements
    and MILP CompilerIntent using Gemini (and NVIDIA RAG context when needed).
    """
    bundle = ai_router.interpret_requirements(
        request.prompt,
        use_rag=request.use_rag,
        require_regulation_context=request.require_regulation_context,
        top_k_context=request.top_k_context,
        allow_fallback=True,
    )
    return InterpretResponse(
        success=True,
        requirements=bundle.requirements.model_dump(),
        compiler_intent=bundle.compiler_intent.model_dump(),
        provider_used=bundle.provider_used,
        fallback_used=bundle.fallback_used,
        rag_context=bundle.rag_context,
        warnings=bundle.warnings,
    )


@router.post("/search", response_model=SemanticSearchResponse, status_code=200)
def semantic_search(
    request: SemanticSearchRequest,
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> SemanticSearchResponse:
    """Run semantic search across indexed building documents via NVIDIA Nemotron embeddings."""
    return ai_router.retrieval_service.retrieve(
        request.query,
        top_k=request.top_k,
        min_score=request.min_score,
        document_id=request.document_id,
    )
