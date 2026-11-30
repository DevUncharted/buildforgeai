from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.dependencies import get_router_service
from app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentRecord,
    DocumentUploadResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from app.services.ai_router import AIRouter

router = APIRouter()


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_and_index_document(
    file: UploadFile = File(...),  # noqa: B008
    caption: str | None = Form(default=None),
    category: str | None = Form(default=None),
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> DocumentUploadResponse:
    """
    Upload a building regulation/guideline/standard document (.pdf, .txt, .md, .csv, .json, .png, .jpg),
    extract text/image content, generate NVIDIA Nemotron embeddings (input_type='document' -> 'passage'),
    and store in the vector database.
    """
    content = await file.read()
    metadata = {}
    if caption:
        metadata["caption"] = caption
    if category:
        metadata["category"] = category

    record = ai_router.document_service.ingest_document(
        filename=file.filename or "uploaded_document.txt",
        content_bytes=content,
        content_type=file.content_type or "application/octet-stream",
        metadata=metadata,
    )
    return DocumentUploadResponse(
        success=True,
        message=f"Indexed '{record.filename}' ({record.chunk_count} chunk(s)).",
        document=record,
    )


@router.get("", response_model=DocumentListResponse, status_code=200)
def list_documents(
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> DocumentListResponse:
    """List all uploaded and indexed building documents."""
    docs = ai_router.document_service.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{document_id}", response_model=DocumentRecord, status_code=200)
def get_document(
    document_id: str,
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> DocumentRecord:
    """Get metadata and indexing status for a single document."""
    doc = ai_router.document_service.get_document(document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return doc


@router.delete("/{document_id}", response_model=DocumentDeleteResponse, status_code=200)
def delete_document(
    document_id: str,
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> DocumentDeleteResponse:
    """Delete an indexed document and its vector chunks from the vector database."""
    deleted_chunks = ai_router.document_service.delete_document(document_id)
    if deleted_chunks < 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return DocumentDeleteResponse(
        success=True,
        document_id=document_id,
        deleted_chunks=deleted_chunks,
        message=f"Deleted document '{document_id}' and {deleted_chunks} chunk(s).",
    )


@router.post("/search", response_model=SemanticSearchResponse, status_code=200)
def search_documents(
    request: SemanticSearchRequest,
    ai_router: AIRouter = Depends(get_router_service),  # noqa: B008
) -> SemanticSearchResponse:
    """Semantic search over indexed documents using NVIDIA Nemotron query embeddings."""
    return ai_router.retrieval_service.retrieve(
        request.query,
        top_k=request.top_k,
        min_score=request.min_score,
        document_id=request.document_id,
    )
