from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.core.config import settings
from app.core.exceptions import AIProviderError, DocumentProcessingError
from app.providers.base_provider import sanitize_error_message
from app.schemas.documents import DocumentRecord
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import BaseVectorStore, VectorChunkInput

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS | IMAGE_EXTENSIONS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """
    Split text into overlapping, semantically coherent chunks while preserving
    paragraph and sentence boundaries wherever possible.
    """
    cleaned = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)
    safe_overlap = max(0, min(overlap, chunk_size // 2))

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            # Prefer splitting on paragraph, newline, sentence end, or space
            search_start = start + max(1, chunk_size // 2)
            split_at = -1
            for sep in ("\n\n", "\n", ". ", "; ", " "):
                pos = cleaned.rfind(sep, search_start, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        next_start = max(start + 1, end - safe_overlap)
        start = next_start

    return chunks


class DocumentService:
    """
    Handles document upload validation, text/image extraction, chunking,
    NVIDIA embedding generation (input_type='document' -> 'passage'), and vector indexing.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_service: EmbeddingService,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        max_upload_bytes: int | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.chunk_size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE_CHARS
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP_CHARS
        self.max_upload_bytes = max_upload_bytes if max_upload_bytes is not None else settings.MAX_UPLOAD_SIZE_BYTES

    @staticmethod
    def extract_text_from_bytes(filename: str, content_bytes: bytes) -> str:
        ext = Path(filename).suffix.lower()
        if ext in PDF_EXTENSIONS:
            try:
                reader = PdfReader(io.BytesIO(content_bytes))
                pages: list[str] = []
                for idx, page in enumerate(reader.pages, start=1):
                    page_text = (page.extract_text() or "").strip()
                    if page_text:
                        pages.append(f"[Page {idx}]\n{page_text}")
                text = "\n\n".join(pages).strip()
                if not text:
                    raise DocumentProcessingError(
                        f"PDF '{filename}' contained no extractable text.",
                        detail="Scanned image-only PDFs require OCR or PNG/JPEG page upload.",
                    )
                return text
            except DocumentProcessingError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise DocumentProcessingError(
                    f"Failed to parse PDF document '{filename}'.",
                    detail=str(exc),
                ) from exc

        if ext in TEXT_EXTENSIONS:
            try:
                decoded = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                decoded = content_bytes.decode("latin-1", errors="replace")

            if ext == ".json":
                try:
                    parsed = json.loads(decoded)
                    return json.dumps(parsed, indent=2)
                except json.JSONDecodeError:
                    return decoded
            return decoded

        raise DocumentProcessingError(
            f"Unsupported document format '{ext}'.",
            detail=f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    def ingest_document(
        self,
        *,
        filename: str,
        content_bytes: bytes,
        content_type: str = "application/octet-stream",
        metadata: dict[str, Any] | None = None,
    ) -> DocumentRecord:
        """Extract, chunk, embed, and store an uploaded building document."""
        if not filename or not filename.strip():
            raise DocumentProcessingError("Filename cannot be empty.")
        if not content_bytes:
            raise DocumentProcessingError(f"Uploaded file '{filename}' is empty.")
        if len(content_bytes) > self.max_upload_bytes:
            raise DocumentProcessingError(
                f"Uploaded file '{filename}' exceeds maximum size of {self.max_upload_bytes} bytes."
            )

        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file extension '{ext}'.",
                detail=f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            )

        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        doc_metadata = dict(metadata or {})
        doc_metadata["extension"] = ext

        record = DocumentRecord(
            document_id=doc_id,
            filename=Path(filename).name,
            content_type=content_type or "application/octet-stream",
            file_size_bytes=len(content_bytes),
            status="indexing",
            chunk_count=0,
            embedding_model=self.embedding_service.model_name,
            embedding_dim=None,
            error_message=None,
            created_at=now,
            updated_at=now,
            metadata=doc_metadata,
        )
        self.vector_store.create_document(record)

        try:
            chunk_inputs: list[VectorChunkInput] = []
            if ext in IMAGE_EXTENSIONS:
                mime = "image/png" if ext == ".png" else "image/jpeg"
                caption = str(doc_metadata.get("caption") or f"Architectural/building diagram image: {record.filename}")
                vec = self.embedding_service.embed_image_document(
                    content_bytes,
                    mime_type=mime,
                    caption=caption,
                )
                chunk_inputs.append(
                    VectorChunkInput(
                        chunk_id=f"{doc_id}_chunk_0",
                        chunk_index=0,
                        content=caption,
                        embedding=vec,
                        modality="image",
                        metadata={"filename": record.filename, "mime_type": mime},
                    )
                )
            else:
                text = self.extract_text_from_bytes(record.filename, content_bytes)
                text_chunks = chunk_text(text, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
                if not text_chunks:
                    raise DocumentProcessingError(f"Document '{record.filename}' produced no non-empty text chunks.")

                vectors = self.embedding_service.embed_document_chunks(text_chunks, modality="text")
                for idx, (chunk_str, vec) in enumerate(zip(text_chunks, vectors, strict=True)):
                    chunk_inputs.append(
                        VectorChunkInput(
                            chunk_id=f"{doc_id}_chunk_{idx}",
                            chunk_index=idx,
                            content=chunk_str,
                            embedding=vec,
                            modality="text",
                            metadata={"filename": record.filename, "char_count": len(chunk_str)},
                        )
                    )

            return self.vector_store.save_indexed_document(record, chunk_inputs)

        except AIProviderError as exc:
            msg = sanitize_error_message(exc.detail or exc.message)
            self.vector_store.update_document_status(doc_id, "failed", error_message=msg)
            raise
        except DocumentProcessingError as exc:
            self.vector_store.update_document_status(doc_id, "failed", error_message=exc.detail or exc.message)
            raise
        except Exception as exc:  # noqa: BLE001
            msg = sanitize_error_message(str(exc))
            self.vector_store.update_document_status(doc_id, "failed", error_message=msg)
            raise DocumentProcessingError(
                f"Failed to index document '{record.filename}'.",
                detail=msg,
            ) from exc

    def list_documents(self) -> list[DocumentRecord]:
        return self.vector_store.list_documents()

    def get_document(self, document_id: str) -> DocumentRecord | None:
        return self.vector_store.get_document(document_id)

    def delete_document(self, document_id: str) -> int:
        return self.vector_store.delete_document(document_id)
