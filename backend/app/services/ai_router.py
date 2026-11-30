from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.config import settings
from app.core.exceptions import AIProviderError, RetrievalError
from app.providers.base_provider import BaseEmbeddingProvider, BaseLLMProvider, sanitize_error_message
from app.providers.gemini_provider import GeminiProvider
from app.providers.nvidia_embedding_provider import NvidiaEmbeddingProvider
from app.schemas.ai_requirements import (
    ParkingRequirement,
    RoomProgramSummary,
    StructuredBuildingRequirements,
)
from app.schemas.documents import AIStatusResponse, ProviderHealthItem, SemanticSearchResponse
from app.schemas.intent import CompilerIntent, RoomCategory
from app.services.ai.parser import parse_requirements_fallback
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService
from app.services.vector_store import BaseVectorStore, SQLiteVectorStore

logger = logging.getLogger(__name__)

REQUIREMENTS_SYSTEM_PROMPT = (
    "You are an expert Architectural Requirements Interpreter for BuildForge AI, "
    "a constraint-driven building compiler.\n"
    "Your ONLY job is to convert the user's natural-language building description into "
    "strict, validated JSON matching the StructuredBuildingRequirements schema.\n"
    "Rules:\n"
    "1. Extract plot dimensions (plot_width_ft, plot_depth_ft, or plot_area_sqft), floors (G+1 = 2), "
    "front_road_setback_ft, room counts (bedrooms, bathrooms, kitchen, living, corridor, pooja), "
    "parking requirements, functional requirements (e.g., sufficient ventilation), constraints, "
    "preferences, and priorities.\n"
    "2. If SOURCED BUILDING REGULATION / GUIDELINE CONTEXT is provided, use it to inform setback, "
    "ventilation, and minimum room size parameters, and list the used filenames in retrieval_sources.\n"
    "3. NEVER invent coordinates or room layouts, and NEVER bypass deterministic MILP constraints.\n"
    "4. If plot dimensions are given as area only (e.g., 2000 sq ft), populate plot_area_sqft."
)

_RAG_TRIGGER_PATTERN = re.compile(
    r"\b(regulation|regulations|bylaw|bylaws|nbc|building code|codes|guideline|guidelines|"
    r"compliance|zoning|ordinance|standard|standards|municipal|setback rule)\b",
    re.IGNORECASE,
)


@dataclass
class InterpretationBundle:
    """Result of AI orchestration requirement interpretation + optional RAG retrieval."""

    requirements: StructuredBuildingRequirements
    compiler_intent: CompilerIntent
    provider_used: str
    fallback_used: bool = False
    rag_context: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class AIRouter:
    """
    Central AI orchestration service coordinating:
    - Requirement interpretation -> GeminiProvider (with deterministic fallback)
    - Document indexing & embeddings -> NvidiaEmbeddingProvider + VectorStore
    - Semantic retrieval -> NvidiaEmbeddingProvider (input_type='query') + VectorStore
    - Context-aware requirement generation -> GeminiProvider
    """

    def __init__(
        self,
        *,
        gemini_provider: BaseLLMProvider | None = None,
        nvidia_provider: BaseEmbeddingProvider | None = None,
        vector_store: BaseVectorStore | None = None,
    ) -> None:
        self.gemini_provider = gemini_provider or GeminiProvider()
        self.nvidia_provider = nvidia_provider or NvidiaEmbeddingProvider()
        self.vector_store = vector_store or SQLiteVectorStore(settings.VECTOR_DB_PATH)
        self.embedding_service = EmbeddingService(self.nvidia_provider)
        self.document_service = DocumentService(self.vector_store, self.embedding_service)
        self.retrieval_service = RetrievalService(self.vector_store, self.embedding_service)

    @staticmethod
    def structured_from_fallback_intent(
        prompt: str,
        intent: CompilerIntent,
        *,
        retrieval_sources: list[str] | None = None,
    ) -> StructuredBuildingRequirements:
        """Convert a regex-parsed CompilerIntent into StructuredBuildingRequirements."""
        bedrooms = sum(1 for r in intent.rooms if r.room_type == RoomCategory.BEDROOM)
        bathrooms = sum(1 for r in intent.rooms if r.room_type == RoomCategory.BATHROOM)
        kitchen = sum(1 for r in intent.rooms if r.room_type == RoomCategory.KITCHEN)
        living = sum(1 for r in intent.rooms if r.room_type == RoomCategory.LIVING)
        corridor = sum(1 for r in intent.rooms if r.room_type == RoomCategory.CORRIDOR)
        pooja = sum(1 for r in intent.rooms if r.room_type == RoomCategory.POOJA)

        lower = prompt.lower()
        parking_match = re.search(r"parking(?:\s+for)?\s+(\d+)\s*car", lower)
        parking_req = bool(parking_match or "parking" in lower or "garage" in lower)
        parking_cap = int(parking_match.group(1)) if parking_match else (1 if parking_req else 0)

        reqs: list[str] = []
        if "ventilation" in lower:
            reqs.append("sufficient ventilation")
        if "daylight" in lower or "natural light" in lower:
            reqs.append("natural daylighting")
        if "vastu" in lower:
            reqs.append("vastu alignment")

        return StructuredBuildingRequirements(
            building_type="residential",
            floors=intent.floors,
            plot_area_sqft=round(intent.plot_width * intent.plot_depth, 2),
            plot_width_ft=intent.plot_width,
            plot_depth_ft=intent.plot_depth,
            front_road_setback_ft=intent.front_road_setback,
            rooms=RoomProgramSummary(
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                kitchen=kitchen,
                living=living,
                corridor=corridor,
                pooja=pooja,
            ),
            room_intents=list(intent.rooms),
            parking=ParkingRequirement(required=parking_req, capacity=parking_cap),
            requirements=reqs,
            vertical_circulation=intent.vertical_circulation,  # type: ignore[arg-type]
            floor_allocation=intent.floor_allocation,  # type: ignore[arg-type]
            families_count=intent.families_count,
            unit_organization=intent.unit_organization,  # type: ignore[arg-type]
            entrance_strategy=intent.entrance_strategy,  # type: ignore[arg-type]
            confidence_score=intent.confidence_score,
            retrieval_sources=retrieval_sources or [],
        )

    def should_use_retrieval(
        self,
        prompt: str,
        *,
        use_rag: bool = False,
        require_regulation_context: bool = False,
    ) -> bool:
        """Decide whether NVIDIA embedding retrieval is required for this request."""
        if require_regulation_context or use_rag:
            return True
        stats = self.vector_store.get_stats()
        if stats["indexed_chunks"] == 0:
            return False
        return bool(_RAG_TRIGGER_PATTERN.search(prompt))

    def retrieve_context(
        self,
        query: str,
        *,
        top_k: int = 4,
        require_regulation_context: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Retrieve relevant document chunks via NVIDIA embeddings + vector database.
        Never fabricates building regulations on failure.
        """
        stats = self.vector_store.get_stats()
        if stats["indexed_chunks"] == 0:
            if require_regulation_context:
                raise RetrievalError(
                    "Building regulation context was required, but no documents are indexed in the knowledge base.",
                    detail="Upload and index building regulation documents before running strict regulation-aware compilation.",
                )
            return [], {
                "enabled": True,
                "status": "empty_index",
                "sources": [],
                "chunks": [],
                "message": "No indexed documents in vector store; proceeded without document context.",
            }

        try:
            search_res: SemanticSearchResponse = self.retrieval_service.retrieve(query, top_k=top_k)
            chunk_dicts = [chunk.model_dump() for chunk in search_res.results]
            sources = list(dict.fromkeys(c["filename"] for c in chunk_dicts))
            return chunk_dicts, {
                "enabled": True,
                "status": "retrieved" if chunk_dicts else "no_matches",
                "sources": sources,
                "chunks": chunk_dicts,
                "latency_ms": search_res.latency_ms,
                "disclaimer": "Retrieved documents are informational references; deterministic MILP & NBC rules govern feasibility.",
            }
        except (AIProviderError, RetrievalError) as exc:
            err_msg = sanitize_error_message(exc.detail or exc.message)
            if require_regulation_context:
                raise RetrievalError(
                    "Semantic retrieval of building regulations failed via NVIDIA embedding service.",
                    detail=err_msg,
                ) from exc
            logger.warning("Optional RAG retrieval failed; continuing without retrieved documents: %s", err_msg)
            return [], {
                "enabled": True,
                "status": "retrieval_failed",
                "sources": [],
                "chunks": [],
                "error": err_msg,
                "message": "Document retrieval failed; processed request without external regulation documents.",
            }

    def interpret_requirements(
        self,
        prompt: str,
        *,
        use_rag: bool = False,
        require_regulation_context: bool = False,
        top_k_context: int = 4,
        allow_fallback: bool = True,
        ai_state: dict[str, Any] | None = None,
    ) -> InterpretationBundle:
        """
        Orchestrate optional semantic retrieval (NVIDIA) + structured requirement
        interpretation (Gemini), validating output into CompilerIntent.
        """
        warnings: list[str] = []
        context_chunks: list[dict[str, Any]] = []
        rag_context: dict[str, Any] = {
            "enabled": False,
            "status": "skipped",
            "sources": [],
            "chunks": [],
        }

        if self.should_use_retrieval(
            prompt,
            use_rag=use_rag,
            require_regulation_context=require_regulation_context,
        ):
            context_chunks, rag_context = self.retrieve_context(
                prompt,
                top_k=top_k_context,
                require_regulation_context=require_regulation_context,
            )
            if rag_context.get("status") == "retrieval_failed":
                warnings.append(
                    f"Semantic document retrieval unavailable ({rag_context.get('error', 'unknown error')}). "
                    "Proceeded without building regulation excerpts."
                )
            elif rag_context.get("status") == "empty_index" and use_rag:
                warnings.append("RAG requested, but no documents are currently indexed.")

        sources = rag_context.get("sources", [])

        if self.gemini_provider.is_configured():
            try:
                structured = self.gemini_provider.generate_structured(
                    prompt,
                    StructuredBuildingRequirements,
                    system_prompt=REQUIREMENTS_SYSTEM_PROMPT,
                    context_chunks=context_chunks or None,
                )
                if sources and not structured.retrieval_sources:
                    structured.retrieval_sources = list(sources)
                intent = structured.to_compiler_intent()
                return InterpretationBundle(
                    requirements=structured,
                    compiler_intent=intent,
                    provider_used=self.gemini_provider.provider_name,
                    fallback_used=False,
                    rag_context=rag_context,
                    warnings=warnings,
                )
            except AIProviderError as exc:
                err_msg = sanitize_error_message(exc.detail or exc.message)
                if ai_state is not None:
                    ai_state["compiler_failed"] = True
                    ai_state["failure_type"] = exc.error_code
                    ai_state["quota_exhausted"] = exc.error_code == "rate_limited"
                if not allow_fallback:
                    raise
                warnings.append(f"Gemini provider failed ({exc.message}); used deterministic rule-based parser fallback.")
                logger.warning("Gemini interpretation fallback triggered: %s", err_msg)
        else:
            if not allow_fallback:
                raise RetrievalError("Gemini provider is not configured and fallback is disabled.")
            warnings.append("Gemini API key is not configured; used deterministic rule-based parser fallback.")

        fallback_intent = parse_requirements_fallback(prompt)
        fallback_structured = self.structured_from_fallback_intent(
            prompt,
            fallback_intent,
            retrieval_sources=sources,
        )
        return InterpretationBundle(
            requirements=fallback_structured,
            compiler_intent=fallback_intent,
            provider_used="local_rule_fallback",
            fallback_used=True,
            rag_context=rag_context,
            warnings=warnings,
        )

    def get_status(self, *, probe: bool = False) -> AIStatusResponse:
        gemini_raw = self.gemini_provider.health_check(probe=probe)
        nvidia_raw = self.nvidia_provider.health_check(probe=probe)
        stats = self.vector_store.get_stats()

        gemini_item = ProviderHealthItem(**gemini_raw)
        nvidia_item = ProviderHealthItem(**nvidia_raw)

        if not gemini_item.configured and not nvidia_item.configured:
            overall = "unconfigured"
        elif gemini_item.status == "connected" and (nvidia_item.status == "connected" or not nvidia_item.configured):
            overall = "healthy" if nvidia_item.configured else "degraded"
        elif gemini_item.status == "connected" or nvidia_item.status == "connected":
            overall = "degraded"
        else:
            overall = "degraded"

        retrieval_status = "ready" if nvidia_item.configured and stats["indexed_chunks"] > 0 else (
            "empty_index" if nvidia_item.configured else "disabled_unconfigured"
        )
        if nvidia_item.status in ("unavailable", "degraded"):
            retrieval_status = nvidia_item.status

        return AIStatusResponse(
            overall_status=overall,  # type: ignore[arg-type]
            gemini=gemini_item,
            nvidia_embedding=nvidia_item,
            semantic_retrieval={
                "status": retrieval_status,
                "vector_db_backend": "sqlite_numpy",
                "indexed_documents": stats["indexed_documents"],
                "total_documents": stats["total_documents"],
                "indexed_chunks": stats["indexed_chunks"],
            },
            startup_validation=settings.validate_startup(),
        )


_default_ai_router: AIRouter | None = None


def get_ai_router() -> AIRouter:
    """Return singleton AIRouter instance for FastAPI dependencies and endpoints."""
    global _default_ai_router
    if _default_ai_router is None:
        _default_ai_router = AIRouter()
    return _default_ai_router
