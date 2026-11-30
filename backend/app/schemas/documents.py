from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    """Metadata and indexing status for an uploaded building regulation/guideline document."""

    document_id: str
    filename: str
    content_type: str
    file_size_bytes: int
    status: Literal["pending", "indexing", "indexed", "failed"]
    chunk_count: int = 0
    embedding_model: str | None = None
    embedding_dim: int | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentUploadResponse(BaseModel):
    success: bool
    message: str
    document: DocumentRecord


class DocumentListResponse(BaseModel):
    documents: list[DocumentRecord]
    total: int


class DocumentDeleteResponse(BaseModel):
    success: bool
    document_id: str
    deleted_chunks: int = 0
    message: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float
    modality: str = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SemanticSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language search query.")
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    document_id: str | None = None


class SemanticSearchResponse(BaseModel):
    success: bool
    query: str
    results: list[RetrievedChunk] = Field(default_factory=list)
    total_indexed_documents: int = 0
    total_indexed_chunks: int = 0
    retrieval_status: str = "ok"
    latency_ms: float | None = None
    error: str | None = None


class ProviderHealthItem(BaseModel):
    provider: str
    role: str
    configured: bool
    status: Literal["connected", "degraded", "unavailable", "unconfigured"]
    model: str
    health: str
    last_success_at: str | None = None
    last_error: str | None = None
    last_latency_ms: float | None = None


class AIStatusResponse(BaseModel):
    overall_status: Literal["healthy", "degraded", "unconfigured"]
    gemini: ProviderHealthItem
    nvidia_embedding: ProviderHealthItem
    semantic_retrieval: dict[str, Any] = Field(default_factory=dict)
    startup_validation: dict[str, Any] = Field(default_factory=dict)


class InterpretRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    use_rag: bool = False
    require_regulation_context: bool = False
    top_k_context: int = Field(default=4, ge=1, le=15)


class InterpretResponse(BaseModel):
    success: bool
    requirements: dict[str, Any]
    compiler_intent: dict[str, Any]
    provider_used: str
    fallback_used: bool = False
    rag_context: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
