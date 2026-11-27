"""Index extracted PDF evidence with the existing Jina and Chroma services."""

from threading import Lock

from app.services.chunking_service import chunk_document
from app.services.embedding_service import JinaEmbeddingService
from app.services.section_service import is_non_evidence_section
from app.services.vector_store import VectorStore


_DOCUMENT_INDEX_LOCK = Lock()


def index_document(
    document,
    *,
    embedding_service: JinaEmbeddingService | None = None,
    vector_store: VectorStore | None = None,
) -> dict[str, int]:
    """Chunk, embed, and index one extracted document, returning safe counts."""
    chunks = chunk_document(document)
    evidence_chunks = [
        chunk for chunk in chunks if not is_non_evidence_section(chunk.section_name)
    ]
    owns_embedding_service = embedding_service is None
    embedder = embedding_service or JinaEmbeddingService()
    try:
        store = vector_store or VectorStore()
        embedded = embedder.embed_documents(evidence_chunks)
        if len(embedded) != len(evidence_chunks):
            raise RuntimeError("Not every evidence chunk received an embedding.")
        indexed_count = store.reindex_document(embedded, document.document_id)
        return {"total_chunks": len(chunks), "indexed_chunks": indexed_count}
    finally:
        if owns_embedding_service:
            embedder.close()


def index_document_unless_complete(document) -> dict[str, str | int | bool | None]:
    """Reuse a completed content-addressed index or index it once per process."""
    with _DOCUMENT_INDEX_LOCK:
        store = VectorStore()
        existing = store.get_complete_document_summary(document.document_id)
        if existing is not None:
            return {
                "document_id": document.document_id,
                "filename": existing["filename"],
                "already_indexed": True,
                "total_chunks": None,
                "indexed_chunks": existing["indexed_chunk_count"],
            }

        counts = index_document(document, vector_store=store)
        return {
            "document_id": document.document_id,
            "filename": document.filename,
            "already_indexed": False,
            "total_chunks": counts["total_chunks"],
            "indexed_chunks": counts["indexed_chunks"],
        }
