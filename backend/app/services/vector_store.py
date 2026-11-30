from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import RetrievalError
from app.schemas.documents import DocumentRecord, RetrievedChunk


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class VectorChunkInput:
    """Chunk + embedding vector ready for vector store persistence."""

    chunk_id: str
    chunk_index: int
    content: str
    embedding: list[float]
    modality: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseVectorStore(ABC):
    """Abstract vector database interface (allows future pgvector/Chroma backends)."""

    @abstractmethod
    def create_document(self, record: DocumentRecord) -> DocumentRecord:
        pass

    @abstractmethod
    def save_indexed_document(self, record: DocumentRecord, chunks: list[VectorChunkInput]) -> DocumentRecord:
        pass

    @abstractmethod
    def update_document_status(
        self,
        document_id: str,
        status: str,
        *,
        error_message: str | None = None,
        chunk_count: int | None = None,
        embedding_dim: int | None = None,
    ) -> DocumentRecord | None:
        pass

    @abstractmethod
    def list_documents(self) -> list[DocumentRecord]:
        pass

    @abstractmethod
    def get_document(self, document_id: str) -> DocumentRecord | None:
        pass

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        pass

    @abstractmethod
    def get_stats(self) -> dict[str, int]:
        pass


class SQLiteVectorStore(BaseVectorStore):
    """
    Zero-infrastructure persistent SQLite + NumPy cosine similarity vector store.
    Stores document metadata, indexing state, text/image chunks, and float32 vectors.
    """

    def __init__(self, db_path: str = "data/buildforge_vectors.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._init_schema()
        except sqlite3.Error as exc:
            raise RetrievalError(
                "Failed to initialize vector database.",
                detail=str(exc),
            ) from exc

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    embedding_model TEXT,
                    embedding_dim INTEGER,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    modality TEXT NOT NULL DEFAULT 'text',
                    embedding_blob BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                    ON document_chunks(document_id);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            content_type=row["content_type"],
            file_size_bytes=row["file_size_bytes"],
            status=row["status"],
            chunk_count=row["chunk_count"],
            embedding_model=row["embedding_model"],
            embedding_dim=row["embedding_dim"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def create_document(self, record: DocumentRecord) -> DocumentRecord:
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO documents (
                        document_id, filename, content_type, file_size_bytes, status,
                        chunk_count, embedding_model, embedding_dim, error_message,
                        created_at, updated_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.document_id,
                        record.filename,
                        record.content_type,
                        record.file_size_bytes,
                        record.status,
                        record.chunk_count,
                        record.embedding_model,
                        record.embedding_dim,
                        record.error_message,
                        record.created_at,
                        record.updated_at,
                        json.dumps(record.metadata),
                    ),
                )
                self._conn.commit()
                return record
            except sqlite3.Error as exc:
                raise RetrievalError("Failed to create document record in vector database.", detail=str(exc)) from exc

    def save_indexed_document(self, record: DocumentRecord, chunks: list[VectorChunkInput]) -> DocumentRecord:
        now = _utc_now()
        embedding_dim = len(chunks[0].embedding) if chunks else record.embedding_dim
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM document_chunks WHERE document_id = ?",
                        (record.document_id,),
                    )
                    for chunk in chunks:
                        vec = np.asarray(chunk.embedding, dtype=np.float32)
                        self._conn.execute(
                            """
                            INSERT INTO document_chunks (
                                chunk_id, document_id, chunk_index, content, modality,
                                embedding_blob, embedding_dim, metadata_json, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                chunk.chunk_id,
                                record.document_id,
                                chunk.chunk_index,
                                chunk.content,
                                chunk.modality,
                                vec.tobytes(),
                                int(vec.shape[0]),
                                json.dumps(chunk.metadata),
                                now,
                            ),
                        )
                    self._conn.execute(
                        """
                        UPDATE documents
                        SET status = ?, chunk_count = ?, embedding_model = ?, embedding_dim = ?,
                            error_message = NULL, updated_at = ?, metadata_json = ?
                        WHERE document_id = ?
                        """,
                        (
                            "indexed",
                            len(chunks),
                            record.embedding_model,
                            embedding_dim,
                            now,
                            json.dumps(record.metadata),
                            record.document_id,
                        ),
                    )
                updated = self.get_document(record.document_id)
                assert updated is not None
                return updated
            except sqlite3.Error as exc:
                raise RetrievalError("Failed to persist indexed chunks to vector database.", detail=str(exc)) from exc

    def update_document_status(
        self,
        document_id: str,
        status: str,
        *,
        error_message: str | None = None,
        chunk_count: int | None = None,
        embedding_dim: int | None = None,
    ) -> DocumentRecord | None:
        now = _utc_now()
        with self._lock:
            try:
                existing = self.get_document(document_id)
                if not existing:
                    return None
                self._conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, error_message = ?, chunk_count = ?, embedding_dim = ?, updated_at = ?
                    WHERE document_id = ?
                    """,
                    (
                        status,
                        error_message,
                        chunk_count if chunk_count is not None else existing.chunk_count,
                        embedding_dim if embedding_dim is not None else existing.embedding_dim,
                        now,
                        document_id,
                    ),
                )
                self._conn.commit()
                return self.get_document(document_id)
            except sqlite3.Error as exc:
                raise RetrievalError("Failed to update document status.", detail=str(exc)) from exc

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT * FROM documents ORDER BY created_at DESC"
                ).fetchall()
                return [self._row_to_document(r) for r in rows]
            except sqlite3.Error as exc:
                raise RetrievalError("Failed to list documents from vector database.", detail=str(exc)) from exc

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                return self._row_to_document(row) if row else None
            except sqlite3.Error as exc:
                raise RetrievalError("Failed to read document from vector database.", detail=str(exc)) from exc

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            try:
                with self._conn:
                    chunk_cur = self._conn.execute(
                        "DELETE FROM document_chunks WHERE document_id = ?",
                        (document_id,),
                    )
                    doc_cur = self._conn.execute(
                        "DELETE FROM documents WHERE document_id = ?",
                        (document_id,),
                    )
                    if doc_cur.rowcount == 0:
                        return -1
                    return chunk_cur.rowcount
            except sqlite3.Error as exc:
                raise RetrievalError("Failed to delete document from vector database.", detail=str(exc)) from exc

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        if q_vec.ndim != 1 or q_vec.size == 0:
            raise RetrievalError("Query embedding vector must be a non-empty 1D vector.")
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            raise RetrievalError("Query embedding vector cannot be all zeros.")
        q_unit = q_vec / q_norm

        with self._lock:
            try:
                sql = """
                    SELECT c.chunk_id, c.document_id, c.chunk_index, c.content, c.modality,
                           c.embedding_blob, c.embedding_dim, c.metadata_json, d.filename
                    FROM document_chunks c
                    JOIN documents d ON d.document_id = c.document_id
                    WHERE d.status = 'indexed'
                """
                params: list[Any] = []
                if document_id:
                    sql += " AND c.document_id = ?"
                    params.append(document_id)

                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.Error as exc:
                raise RetrievalError("Vector similarity query failed.", detail=str(exc)) from exc

        if not rows:
            return []

        scored: list[RetrievedChunk] = []
        q_dim = int(q_unit.shape[0])
        for row in rows:
            if row["embedding_dim"] != q_dim:
                continue
            vec = np.frombuffer(row["embedding_blob"], dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            if v_norm == 0.0:
                continue
            similarity = float(np.dot(vec / v_norm, q_unit))
            if similarity < min_score:
                continue
            scored.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    filename=row["filename"],
                    chunk_index=row["chunk_index"],
                    content=row["content"],
                    score=round(similarity, 6),
                    modality=row["modality"],
                    metadata=json.loads(row["metadata_json"] or "{}"),
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            try:
                doc_count = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'indexed'"
                ).fetchone()["cnt"]
                total_docs = self._conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()["cnt"]
                chunk_count = self._conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM document_chunks c
                    JOIN documents d ON d.document_id = c.document_id
                    WHERE d.status = 'indexed'
                    """
                ).fetchone()["cnt"]
                return {
                    "total_documents": int(total_docs),
                    "indexed_documents": int(doc_count),
                    "indexed_chunks": int(chunk_count),
                }
            except sqlite3.Error as exc:
                raise RetrievalError("Failed to query vector database statistics.", detail=str(exc)) from exc
