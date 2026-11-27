"""Run PDF extraction, checkpoint reuse, Chroma storage, and semantic search."""

import argparse
import asyncio
import hashlib
import sys
from pathlib import Path

from fastapi import UploadFile

from app.config import JINA_EMBEDDING_DIMENSIONS
from app.services.chunking_service import chunk_document
from app.services.document_service import DocumentUploadError, ExtractedDocument, extract_uploaded_pdf
from app.services.embedding_service import EmbeddingServiceError, JinaEmbeddingService
from app.services.vector_store import (
    COLLECTION_NAME,
    VectorStore,
    VectorStoreError,
)


TEST_QUESTION = "How is deep learning used to classify skin lesions?"


async def extract_pdf(path: Path) -> ExtractedDocument:
    """Reuse the existing PDF upload extraction path."""
    with path.open("rb") as source:
        upload = UploadFile(filename=path.name, file=source)
        return await extract_uploaded_pdf(upload)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Embed a PDF, store its vectors in ChromaDB, and run semantic search."
    )
    parser.add_argument("pdf", type=Path, help="path to a local PDF")
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF file not found: {args.pdf}")

    try:
        document = asyncio.run(extract_pdf(args.pdf))
        chunks = chunk_document(document)
        document_id = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
        with JinaEmbeddingService() as embedding_service:
            embedded = embedding_service.embed_documents(chunks)
            if len(embedded) != len(chunks):
                raise EmbeddingServiceError("Checkpoint did not provide an embedding for every chunk.")
            if any(
                item.model != embedding_service.model
                or len(item.embedding) != JINA_EMBEDDING_DIMENSIONS
                for item in embedded
            ):
                raise EmbeddingServiceError(
                    "Cached embeddings do not match the configured model or dimensions."
                )

            vector_store = VectorStore()
            vector_store.add_documents(embedded, document_id=document_id)
            stored_for_document = vector_store.count_document_vectors(document_id)
            query_embedding = embedding_service.embed_query(TEST_QUESTION)
            results = vector_store.search(query_embedding, top_k=5)
    except (
        OSError,
        DocumentUploadError,
        EmbeddingServiceError,
        VectorStoreError,
        ValueError,
    ) as error:
        print(f"Unable to run vector-store pipeline: {error}", file=sys.stderr)
        return 1

    print(f"PDF filename: {document.filename}")
    print(f"Chunks: {len(chunks)}")
    print(f"Vectors stored for this PDF: {stored_for_document}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Test question: {TEST_QUESTION}")
    print("Retrieved chunks:")
    for result in results:
        print(
            f"- chunk {result.chunk_index}, page {result.page_number}, "
            f"distance {result.distance:.6f}\n  {result.text}"
        )
    print(f"Overall success: {stored_for_document == len(chunks) and len(results) > 0}")
    return 0 if stored_for_document == len(chunks) and results else 1


if __name__ == "__main__":
    raise SystemExit(main())
