"""
Document embedding generation for vector search.
Uses HuggingFace sentence-transformers (free, local, no API key needed).
"""

import logging
from typing import List, Optional
from datetime import datetime, timedelta
from pathlib import Path

from sentence_transformers import SentenceTransformer

from ingestion.chunker import DocumentChunk
from settings import load_settings

logger = logging.getLogger(__name__)

settings = load_settings()
EMBEDDING_MODEL = settings.embedding_model
EMBEDDING_DIMENSION = settings.embedding_dimension

_model = SentenceTransformer(EMBEDDING_MODEL)


def _detectar_lifecycle(source_path: str):
    """Detecta lifecycle e data de expiração baseado na subpasta do arquivo."""
    path = source_path.lower()

    if "temporary" in path:
        return "temporary", (datetime.now() + timedelta(days=7)).isoformat()
    elif "session" in path:
        return "session", None
    else:
        return "permanent", None


class EmbeddingGenerator:
    """Generates embeddings for document chunks using HuggingFace models."""

    def __init__(self, model: str = EMBEDDING_MODEL, batch_size: int = 64):
        self.model_name = model
        self.batch_size = batch_size
        self.model = _model
        self.config = {"dimensions": EMBEDDING_DIMENSION, "max_tokens": 512}

    def _encode(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embeddings.tolist()

    async def generate_embedding(self, text: str) -> List[float]:
        return self._encode([text])[0]

    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    async def embed_chunks(
        self,
        chunks: List[DocumentChunk],
        progress_callback: Optional[callable] = None
    ) -> List[DocumentChunk]:
        if not chunks:
            return chunks

        logger.info(f"Generating embeddings for {len(chunks)} chunks")

        embedded_chunks = []
        total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[i:i + self.batch_size]
            batch_texts = [chunk.content for chunk in batch_chunks]

            embeddings = await self.generate_embeddings_batch(batch_texts)

            for chunk, embedding in zip(batch_chunks, embeddings):
                # Detecta lifecycle pela subpasta do arquivo
                source = chunk.metadata.get("source", "")
                lifecycle, expires_at = _detectar_lifecycle(source)

                embedded_chunk = DocumentChunk(
                    content=chunk.content,
                    index=chunk.index,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    metadata={
                        **chunk.metadata,
                        "embedding_model": self.model_name,
                        "embedding_generated_at": datetime.now().isoformat(),
                        "lifecycle": lifecycle,
                        "expires_at": expires_at,
                    },
                    token_count=chunk.token_count
                )
                embedded_chunk.embedding = embedding
                embedded_chunks.append(embedded_chunk)

            current_batch = (i // self.batch_size) + 1
            if progress_callback:
                progress_callback(current_batch, total_batches)

            logger.info(f"Processed batch {current_batch}/{total_batches}")

        logger.info(f"Generated embeddings for {len(embedded_chunks)} chunks")
        return embedded_chunks

    async def embed_query(self, query: str) -> List[float]:
        return await self.generate_embedding(query)

    def get_embedding_dimension(self) -> int:
        return self.config["dimensions"]


def create_embedder(model: str = EMBEDDING_MODEL, **kwargs) -> EmbeddingGenerator:
    return EmbeddingGenerator(model=model, **kwargs)