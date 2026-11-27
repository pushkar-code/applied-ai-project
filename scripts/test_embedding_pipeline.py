"""Run PDF extraction, chunking, and Jina embedding for a local PDF."""

import argparse
import asyncio
import sys
from pathlib import Path

from fastapi import UploadFile

from app.services.chunking_service import chunk_document
from app.services.document_service import DocumentUploadError, ExtractedDocument, extract_uploaded_pdf
from app.services.embedding_service import (
    EMBEDDING_DIMENSIONS,
    EmbeddingServiceError,
    JinaEmbeddingService,
    get_embedding_model,
)


async def extract_pdf(path: Path) -> ExtractedDocument:
    """Reuse the existing upload-based extraction service."""
    with path.open("rb") as source:
        upload = UploadFile(filename=path.name, file=source)
        return await extract_uploaded_pdf(upload)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract, chunk, and embed a PDF using Jina AI."
    )
    parser.add_argument("pdf", type=Path, help="path to a PDF file")
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF file not found: {args.pdf}")

    try:
        document = asyncio.run(extract_pdf(args.pdf))
        chunks = chunk_document(document)
        with JinaEmbeddingService() as embedding_service:
            embedded = embedding_service.embed_documents(chunks)
            model = embedding_service.model
    except (OSError, DocumentUploadError, EmbeddingServiceError, ValueError) as error:
        print(f"Unable to run embedding pipeline: {error}", file=sys.stderr)
        return 1

    dimensions = len(embedded[0].embedding) if embedded else EMBEDDING_DIMENSIONS
    successful = len(embedded) == len(chunks) and all(
        len(item.embedding) == EMBEDDING_DIMENSIONS for item in embedded
    )
    print(f"PDF filename: {document.filename}")
    print(f"Extracted pages: {document.total_pages}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embedded chunks: {len(embedded)}")
    print(f"Embedding model: {model if chunks else get_embedding_model()}")
    print(f"Embedding dimensions: {dimensions}")
    print("First three chunks:")
    for item in embedded[:3]:
        print(
            f"- chunk {item.chunk.chunk_index}, page {item.chunk.page_number}, "
            f"dimensions {len(item.embedding)}"
        )
    print(f"Overall success: {successful}")
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
