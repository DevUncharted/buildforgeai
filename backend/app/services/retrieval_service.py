from __future__ import annotations

import time

from app.core.exceptions import AIProviderError, RetrievalError
from app.schemas.documents import SemanticSearchResponse
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import BaseVectorStore


class RetrievalService:
    """
    Semantic retrieval pipeline: embeds user queries via NVIDIA Nemotron
    (input_type='query') and searches the vector database for relevant chunks.
    """

    def __init__(self, vector_store: BaseVectorStore, embedding_service: EmbeddingService) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        document_id: str | None = None,
    ) -> SemanticSearchResponse:
        if not query or not query.strip():
            raise RetrievalError("Search query cannot be empty.")

        stats = self.vector_store.get_stats()
        if stats["indexed_chunks"] == 0:
            return SemanticSearchResponse(
                success=True,
                query=query,
                results=[],
                total_indexed_documents=stats["indexed_documents"],
                total_indexed_chunks=0,
                retrieval_status="empty_index",
                latency_ms=0.0,
            )

        started = time.perf_counter()
        try:
            query_vector = self.embedding_service.embed_query(query)
            chunks = self.vector_store.search(
                query_vector,
                top_k=top_k,
                min_score=min_score,
                document_id=document_id,
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return SemanticSearchResponse(
                success=True,
                query=query,
                results=chunks,
                total_indexed_documents=stats["indexed_documents"],
                total_indexed_chunks=stats["indexed_chunks"],
                retrieval_status="ok",
                latency_ms=latency_ms,
            )
        except AIProviderError:
            raise
        except RetrievalError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError("Semantic retrieval failed.", detail=str(exc)) from exc
