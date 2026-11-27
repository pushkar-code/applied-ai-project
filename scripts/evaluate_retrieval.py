"""Reindex one PDF and evaluate its top-five semantic search results."""

import argparse
import asyncio
import hashlib
import sys
from pathlib import Path

from fastapi import UploadFile

from app.services.chunking_service import chunk_document
from app.services.document_service import DocumentUploadError, ExtractedDocument, extract_uploaded_pdf
from app.services.embedding_service import (
    EMBEDDING_DIMENSIONS,
    EmbeddedChunk,
    EmbeddingServiceError,
    JinaEmbeddingService,
)
from app.services.section_service import is_non_evidence_section
from app.services.vector_store import (
    COLLECTION_NAME,
    RetrievalResult,
    VectorStore,
    VectorStoreError,
)


EVALUATION_QUESTIONS = (
    "How is deep learning used to classify skin lesions?",
    "Which deep learning architectures were used?",
    "Which dataset was used?",
    "What preprocessing techniques were applied?",
    "What were the study's findings?",
)


async def extract_pdf(path: Path) -> ExtractedDocument:
    with path.open("rb") as source:
        upload = UploadFile(filename=path.name, file=source)
        return await extract_uploaded_pdf(upload)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reindex one research paper and print five retrieval evaluations."
    )
    parser.add_argument("pdf", type=Path, help="path to the PDF being evaluated")
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF file not found: {args.pdf}")

    try:
        document = asyncio.run(extract_pdf(args.pdf))
        chunks = chunk_document(document)
        document_id = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
        vector_store = VectorStore()
        with JinaEmbeddingService() as embedding_service:
            evidence_chunks = [
                chunk for chunk in chunks if not is_non_evidence_section(chunk.section_name)
            ]
            cached = vector_store.get_reusable_embeddings(
                evidence_chunks,
                document_id,
                model=embedding_service.model,
            )
            missing = [
                chunk for chunk in evidence_chunks if chunk.chunk_index not in cached
            ]
            newly_embedded = embedding_service.embed_documents(missing)
            vectors = dict(cached)
            vectors.update(
                {item.chunk.chunk_index: item.embedding for item in newly_embedded}
            )
            if len(vectors) != len(evidence_chunks) or any(
                len(vector) != EMBEDDING_DIMENSIONS for vector in vectors.values()
            ):
                raise EmbeddingServiceError("Not every evidence chunk has a valid embedding.")
            embedded = [
                EmbeddedChunk(chunk, vectors[chunk.chunk_index], embedding_service.model)
                for chunk in evidence_chunks
            ]
            indexed_count = vector_store.reindex_document(embedded, document_id)

            evaluated: list[
                tuple[str, list[RetrievalResult], list[RetrievalResult]]
            ] = []
            for question in EVALUATION_QUESTIONS:
                query_embedding = embedding_service.embed_query(question)
                baseline = vector_store.search(
                    query_embedding,
                    top_k=5,
                    candidate_k=15,
                    document_id=document_id,
                    exclude_reference_sections=True,
                    rerank=False,
                )
                reranked = vector_store.search(
                    query_embedding,
                    top_k=5,
                    candidate_k=15,
                    document_id=document_id,
                    query_text=question,
                )
                evaluated.append((question, baseline, reranked))
    except (
        OSError,
        DocumentUploadError,
        EmbeddingServiceError,
        VectorStoreError,
        ValueError,
    ) as error:
        print(f"Unable to evaluate retrieval: {error}", file=sys.stderr)
        return 1

    print(f"PDF: {document.filename}")
    print(f"Chunks: {len(chunks)}")
    print(f"Vectors indexed for selected document: {indexed_count}")
    print(f"Collection: {COLLECTION_NAME}")
    for question, baseline, results in evaluated:
        print(f"\nQuestion: {question}")
        print(
            "Dense top-five order: "
            + ", ".join(
                f"{result.chunk_index}(p.{result.page_number})" for result in baseline
            )
        )
        if not results:
            print("  No results")
            continue
        print("Reranked results:")
        for rank, result in enumerate(results, start=1):
            section = result.section_name or "Unclassified"
            print(
                f"  {rank}. chunk={result.chunk_index} page={result.page_number} "
                f"section={section!r} cosine_distance={result.distance:.6f} "
                f"reranking_score={result.reranking_score:.6f}"
            )
            print(f"     Retrieved text: {result.text.strip()}")
    return 0 if all(results for _, _, results in evaluated) else 1


if __name__ == "__main__":
    raise SystemExit(main())
