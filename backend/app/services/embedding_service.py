from __future__ import annotations

from typing import Literal

from app.core.exceptions import EmbeddingProviderError
from app.providers.base_provider import BaseEmbeddingProvider
from app.providers.nvidia_embedding_provider import encode_image_bytes_to_data_url


class EmbeddingService:
    """
    Coordinates embedding generation using an isolated BaseEmbeddingProvider
    (NVIDIA Nemotron 3.5 Embed 1B by default).
    """

    def __init__(self, provider: BaseEmbeddingProvider, batch_size: int = 16) -> None:
        self.provider = provider
        self.batch_size = max(1, batch_size)

    @property
    def model_name(self) -> str:
        return self.provider.model_name

    def is_available(self) -> bool:
        return self.provider.is_configured()

    def embed_document_chunks(
        self,
        chunks: list[str],
        *,
        modality: Literal["text", "image", "text_image"] | None = None,
    ) -> list[list[float]]:
        """Embed document passages/chunks in bounded batches using document/passage input_type."""
        if not chunks:
            return []

        all_vectors: list[list[float]] = []
        expected_dim: int | None = None
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            vectors = self.provider.embed_documents(batch, modality=modality)
            if len(vectors) != len(batch):
                raise EmbeddingProviderError(
                    f"Batch embedding count mismatch: sent {len(batch)}, got {len(vectors)}.",
                    provider=self.provider.provider_name,
                    error_code="vector_count_mismatch",
                )
            for vec in vectors:
                if expected_dim is None:
                    expected_dim = len(vec)
                elif len(vec) != expected_dim:
                    raise EmbeddingProviderError(
                        f"Embedding dimension mismatch across batches: {expected_dim} vs {len(vec)}.",
                        provider=self.provider.provider_name,
                        error_code="dimension_mismatch",
                    )
            all_vectors.extend(vectors)
        return all_vectors

    def embed_image_document(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        caption: str | None = None,
    ) -> list[float]:
        """Embed an image document (PNG/JPEG) using NVIDIA Nemotron's base64 data URL format."""
        data_url = encode_image_bytes_to_data_url(image_bytes, mime_type=mime_type)
        if caption and caption.strip():
            combined = f"{caption.strip()} <img src=\"{data_url}\" />"
            vectors = self.provider.embed_documents([combined], modality="text_image")
        else:
            vectors = self.provider.embed_documents([data_url], modality="image")
        return vectors[0]

    def embed_query(self, query: str) -> list[float]:
        """Embed a user search query using input_type='query'."""
        return self.provider.embed_query(query)
