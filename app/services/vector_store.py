"""Persistent ChromaDB storage and semantic search for precomputed vectors."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import chromadb

from app.config import JINA_EMBEDDING_DIMENSIONS, get_jina_embedding_model
from app.services.embedding_service import EmbeddedChunk
from app.services.reranking_service import rerank_candidates
from app.services.section_service import (
    is_article_metadata_section,
    is_front_matter_section,
    is_reference_section,
)


COLLECTION_NAME = "research_papers"
DEFAULT_PERSIST_DIRECTORY = Path("data/chroma_db")
INDEX_SCHEMA_VERSION = 3


class VectorStoreError(Exception):
    """Base class for vector storage and retrieval failures."""


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when the collection is incompatible with the configured vectors."""


class VectorStoreInputError(VectorStoreError):
    """Raised when document or query data is invalid."""


class DuplicateChunkError(VectorStoreError):
    """Raised when an existing chunk ID refers to different source content."""


class VectorStoreStaleIndexError(VectorStoreError):
    """Raised when stored vectors predate the current section metadata schema."""


@dataclass(frozen=True)
class RetrievalResult:
    """One semantically retrieved source chunk and its cosine distance."""

    text: str
    filename: str
    page_number: int
    chunk_index: int
    document_id: str
    distance: float
    start_char: int | None = None
    end_char: int | None = None
    section_name: str | None = None
    reranking_score: float | None = None
    candidate_count: int = 0


class VectorStore:
    """Store Jina vectors explicitly and query them without embedding functions."""

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        *,
        model: str | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.model = model or get_jina_embedding_model()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        try:
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except Exception as error:
            raise VectorStoreConfigurationError(
                "Could not initialize the persistent ChromaDB collection."
            ) from error
        collection_metadata = self._collection.metadata or {}
        if collection_metadata.get("hnsw:space") != "cosine":
            raise VectorStoreConfigurationError(
                "The research_papers collection must use cosine distance."
            )

    def add_documents(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
        document_id: str,
        *,
        exclude_reference_sections: bool = True,
        exclude_front_matter: bool = True,
        exclude_article_metadata: bool = True,
    ) -> int:
        """Insert unique chunks, skipping bibliography sections by default."""
        prepared = self._prepare_document(
            embedded_chunks,
            document_id,
            exclude_reference_sections,
            exclude_front_matter,
            exclude_article_metadata,
        )
        if not prepared["ids"]:
            return 0
        try:
            existing = self._collection.get(
                ids=prepared["ids"], include=["documents", "metadatas"]
            )
            existing_by_id = {
                existing_id: (existing["documents"][index], existing["metadatas"][index])
                for index, existing_id in enumerate(existing["ids"])
            }
            new_positions: list[int] = []
            for position, chunk_id in enumerate(prepared["ids"]):
                previous = existing_by_id.get(chunk_id)
                if previous is None:
                    new_positions.append(position)
                elif previous != (
                    prepared["documents"][position], prepared["metadatas"][position]
                ):
                    raise DuplicateChunkError(
                        f"Chunk ID {chunk_id!r} already exists with different content or metadata."
                    )
            if not new_positions:
                return 0
            self._collection.add(
                ids=[prepared["ids"][index] for index in new_positions],
                documents=[prepared["documents"][index] for index in new_positions],
                metadatas=[prepared["metadatas"][index] for index in new_positions],
                embeddings=[prepared["embeddings"][index] for index in new_positions],
            )
            return len(new_positions)
        except DuplicateChunkError:
            raise
        except Exception as error:
            raise VectorStoreError("Could not add document vectors to ChromaDB.") from error

    def reindex_document(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
        document_id: str,
        *,
        exclude_reference_sections: bool = True,
        exclude_front_matter: bool = True,
        exclude_article_metadata: bool = True,
    ) -> int:
        """Rebuild one document while retaining other documents in the collection.

        New records are validated and upserted before obsolete records for this
        document are removed. A failed validation or upsert therefore leaves
        the old index available.
        """
        document_id = _validate_document_id(document_id)
        prepared = self._prepare_document(
            embedded_chunks,
            document_id,
            exclude_reference_sections,
            exclude_front_matter,
            exclude_article_metadata,
        )
        try:
            existing = self._collection.get(
                where={"document_id": document_id}, include=["metadatas"]
            )["ids"]
            if prepared["ids"]:
                self._collection.upsert(
                    ids=prepared["ids"],
                    documents=prepared["documents"],
                    metadatas=prepared["metadatas"],
                    embeddings=prepared["embeddings"],
                )
            stale_ids = [chunk_id for chunk_id in existing if chunk_id not in set(prepared["ids"])]
            if stale_ids:
                self._collection.delete(ids=stale_ids)
            if prepared["ids"]:
                completed_metadatas = [
                    {**metadata, "index_status": "complete"}
                    for metadata in prepared["metadatas"]
                ]
                self._collection.update(
                    ids=prepared["ids"], metadatas=completed_metadatas
                )
            return len(prepared["ids"])
        except Exception as error:
            raise VectorStoreError("Could not safely rebuild the selected document index.") from error

    def _prepare_document(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
        document_id: str,
        exclude_reference_sections: bool,
        exclude_front_matter: bool,
        exclude_article_metadata: bool,
    ) -> dict[str, list]:
        document_id = _validate_document_id(document_id)
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        embeddings: list[list[float]] = []
        seen_ids: set[str] = set()
        for embedded in embedded_chunks:
            chunk = embedded.chunk
            if exclude_reference_sections and is_reference_section(chunk.section_name):
                continue
            if exclude_front_matter and is_front_matter_section(chunk.section_name):
                continue
            if exclude_article_metadata and is_article_metadata_section(chunk.section_name):
                continue
            if embedded.model != self.model:
                raise VectorStoreInputError(
                    f"Chunk {chunk.chunk_index} uses model {embedded.model!r}; "
                    f"expected {self.model!r}."
                )
            vector = _validate_vector(embedded.embedding)
            chunk_id = f"{document_id}:{chunk.chunk_index}"
            if chunk_id in seen_ids:
                raise VectorStoreInputError(f"Duplicate chunk index {chunk.chunk_index} in input.")
            seen_ids.add(chunk_id)
            ids.append(chunk_id)
            documents.append(chunk.text)
            embeddings.append(vector)
            metadata: dict[str, str | int] = {
                "document_id": document_id,
                "filename": chunk.filename,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "embedding_model": embedded.model,
                "section_schema_version": INDEX_SCHEMA_VERSION,
            }
            if chunk.section_name:
                metadata["section_name"] = chunk.section_name
            metadatas.append(metadata)
        expected_chunk_count = len(ids)
        for metadata in metadatas:
            metadata["index_status"] = "pending"
            metadata["expected_indexed_chunk_count"] = expected_chunk_count
        return {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": embeddings,
        }

    def _ensure_index_schema_current(self, where: dict | None) -> None:
        stored = self._collection.get(where=where, include=["metadatas"])
        stale_document_ids = sorted(
            {
                metadata.get("document_id", "unknown")
                for metadata in stored["metadatas"]
                if metadata.get("section_schema_version") != INDEX_SCHEMA_VERSION
            }
        )
        if stale_document_ids:
            raise VectorStoreStaleIndexError(
                "Stored vectors need section-aware reindexing for document ID(s): "
                + ", ".join(stale_document_ids)
                + ". Call reindex_document() for each affected document."
            )

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        document_id: str | None = None,
        *,
        document_ids: Sequence[str] | None = None,
        candidate_k: int = 15,
        section_name: str | None = None,
        exclude_reference_sections: bool = True,
        exclude_front_matter: bool = True,
        exclude_article_metadata: bool = True,
        query_text: str | None = None,
        rerank: bool = True,
    ) -> list[RetrievalResult]:
        """Get an initial candidate set, then apply section/reference filters."""
        vector = _validate_vector(query_embedding)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise VectorStoreInputError("top_k must be a positive integer.")
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k <= 0:
            raise VectorStoreInputError("candidate_k must be a positive integer.")
        if document_id is not None and document_ids is not None:
            raise VectorStoreInputError("Provide document_id or document_ids, not both.")
        if document_id is not None:
            document_id = _validate_document_id(document_id)
        if document_ids is not None:
            if isinstance(document_ids, (str, bytes)) or not isinstance(document_ids, Sequence):
                raise VectorStoreInputError("document_ids must be a non-empty sequence of IDs.")
            if not document_ids:
                raise VectorStoreInputError("document_ids must not be empty.")
            document_ids = tuple(dict.fromkeys(_validate_document_id(item) for item in document_ids))
        if section_name is not None and (not isinstance(section_name, str) or not section_name.strip()):
            raise VectorStoreInputError("section_name must be a non-empty string when provided.")
        if query_text is not None and (not isinstance(query_text, str) or not query_text.strip()):
            raise VectorStoreInputError("query_text must not be empty when provided.")

        try:
            available = self._collection.count()
            if available == 0:
                return []
            if document_id is not None:
                where = {"document_id": document_id}
            elif document_ids is not None and len(document_ids) > 1:
                where = {"document_id": {"$in": list(document_ids)}}
            elif document_ids is not None:
                where = {"document_id": document_ids[0]}
            else:
                where = None
            self._ensure_index_schema_current(where)
            matched = available
            if where:
                matched = len(
                    self._collection.get(where=where, include=["metadatas"])["ids"]
                )
            if matched == 0:
                return []
            response = self._collection.query(
                query_embeddings=[vector],
                n_results=min(max(top_k, candidate_k), matched),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            texts = response["documents"][0]
            metadatas = response["metadatas"][0]
            distances = response["distances"][0]
            candidate_count = len(texts)
            results: list[RetrievalResult] = []
            for text, metadata, distance in zip(texts, metadatas, distances):
                result_section = metadata.get("section_name")
                if exclude_reference_sections and is_reference_section(result_section):
                    continue
                if exclude_front_matter and is_front_matter_section(result_section):
                    continue
                if exclude_article_metadata and is_article_metadata_section(result_section):
                    continue
                if section_name and (result_section or "").casefold() != section_name.strip().casefold():
                    continue
                results.append(
                    RetrievalResult(
                        text=text,
                        filename=metadata["filename"],
                        page_number=int(metadata["page_number"]),
                        chunk_index=int(metadata["chunk_index"]),
                        document_id=metadata["document_id"],
                        distance=float(distance),
                        start_char=(int(metadata["start_char"]) if "start_char" in metadata else None),
                        end_char=(int(metadata["end_char"]) if "end_char" in metadata else None),
                        section_name=result_section,
                    )
                )
            if rerank and query_text:
                ranked = rerank_candidates(query_text, results)
                return [
                    replace(
                        results[item.candidate_index],
                        reranking_score=item.score,
                        candidate_count=candidate_count,
                    )
                    for item in ranked[:top_k]
                ]
            return [replace(result, candidate_count=candidate_count) for result in results[:top_k]]
        except VectorStoreError:
            raise
        except Exception as error:
            raise VectorStoreError("Could not search the ChromaDB collection.") from error

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks for one document without affecting other documents."""
        document_id = _validate_document_id(document_id)
        try:
            matching = self._collection.get(
                where={"document_id": document_id}, include=["metadatas"]
            )
            ids = matching["ids"]
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as error:
            raise VectorStoreError("Could not delete the requested document vectors.") from error

    def count_documents(self) -> int:
        """Return the number of stored chunk vectors in the collection."""
        try:
            return int(self._collection.count())
        except Exception as error:
            raise VectorStoreError("Could not count vectors in the ChromaDB collection.") from error

    def count_document_vectors(self, document_id: str) -> int:
        """Return the number of chunk vectors stored for one document ID."""
        document_id = _validate_document_id(document_id)
        try:
            return len(
                self._collection.get(
                    where={"document_id": document_id}, include=["metadatas"]
                )["ids"]
            )
        except Exception as error:
            raise VectorStoreError("Could not count vectors for the requested document.") from error

    def get_complete_document_summary(
        self, document_id: str
    ) -> dict[str, str | int] | None:
        """Return a document summary only when its complete index is committed."""
        document_id = _validate_document_id(document_id)
        try:
            metadatas = self._collection.get(
                where={"document_id": document_id}, include=["metadatas"]
            )["metadatas"]
            if not metadatas:
                return None
            expected_counts = {
                metadata.get("expected_indexed_chunk_count")
                for metadata in metadatas
            }
            if (
                len(expected_counts) != 1
                or next(iter(expected_counts)) != len(metadatas)
                or any(metadata.get("index_status") != "complete" for metadata in metadatas)
            ):
                return None
            return {
                "document_id": document_id,
                "filename": metadatas[0]["filename"],
                "indexed_chunk_count": len(metadatas),
            }
        except Exception as error:
            raise VectorStoreError("Could not verify the requested document index.") from error

    def get_reusable_embeddings(
        self,
        chunks: Sequence,
        document_id: str,
        *,
        model: str | None = None,
    ) -> dict[int, list[float]]:
        """Reuse only stored vectors whose text and source offsets still match."""
        document_id = _validate_document_id(document_id)
        expected_model = model or self.model
        try:
            stored = self._collection.get(
                where={"document_id": document_id},
                include=["documents", "metadatas", "embeddings"],
            )
            vectors_by_content: dict[tuple, list[float]] = {}
            for position, (text, metadata) in enumerate(
                zip(stored["documents"], stored["metadatas"])
            ):
                if metadata.get("embedding_model") != expected_model:
                    continue
                identity = (
                    metadata.get("filename"),
                    metadata.get("page_number"),
                    metadata.get("start_char"),
                    metadata.get("end_char"),
                    text,
                )
                try:
                    vectors_by_content[identity] = _validate_vector(
                        list(stored["embeddings"][position])
                    )
                except (TypeError, VectorStoreInputError):
                    continue
            reusable: dict[int, list[float]] = {}
            for chunk in chunks:
                identity = (
                    chunk.filename,
                    chunk.page_number,
                    chunk.start_char,
                    chunk.end_char,
                    chunk.text,
                )
                vector = vectors_by_content.get(identity)
                if vector is not None:
                    reusable[chunk.chunk_index] = vector
            return reusable
        except Exception as error:
            raise VectorStoreError("Could not validate existing vectors for reuse.") from error

    def list_documents(self) -> list[str]:
        """Return sorted unique document IDs stored in the collection."""
        return [document["document_id"] for document in self.list_document_summaries()]

    def list_document_summaries(self) -> list[dict[str, str | int]]:
        """Aggregate indexed chunk metadata into one summary per document."""
        try:
            stored = self._collection.get(include=["metadatas"])
            documents: dict[str, dict[str, str | int]] = {}
            for metadata in stored["metadatas"]:
                document_id = metadata["document_id"]
                document = documents.setdefault(
                    document_id,
                    {
                        "document_id": document_id,
                        "filename": metadata["filename"],
                        "indexed_chunk_count": 0,
                    },
                )
                document["indexed_chunk_count"] += 1
            return [documents[document_id] for document_id in sorted(documents)]
        except Exception as error:
            raise VectorStoreError("Could not list stored documents.") from error


def _validate_document_id(document_id: str) -> str:
    if not isinstance(document_id, str) or not document_id.strip():
        raise VectorStoreInputError("document_id must be a non-empty string.")
    return document_id.strip()


def _validate_vector(vector: Sequence[float]) -> list[float]:
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise VectorStoreInputError("Embedding must be a numeric vector.")
    if len(vector) != JINA_EMBEDDING_DIMENSIONS:
        raise VectorStoreInputError(
            f"Embedding has {len(vector)} dimensions; expected {JINA_EMBEDDING_DIMENSIONS}."
        )
    try:
        values = [float(value) for value in vector]
    except (TypeError, ValueError, OverflowError):
        raise VectorStoreInputError("Embedding contains a non-numeric value.") from None
    if not all(math.isfinite(value) for value in values):
        raise VectorStoreInputError("Embedding contains a non-finite value.")
    return values
