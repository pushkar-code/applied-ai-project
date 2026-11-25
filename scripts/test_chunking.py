"""Run PDF extraction and chunking from the command line for a local PDF."""

import argparse
import asyncio
import sys
from pathlib import Path

from fastapi import UploadFile

from app.services.chunking_service import TextChunk, chunk_document
from app.services.document_service import DocumentUploadError, extract_uploaded_pdf


async def extract_pdf(path: Path):
    """Use the same upload-based document service as the API endpoint."""
    handle = path.open("rb")
    upload = UploadFile(filename=path.name, file=handle)
    try:
        return await extract_uploaded_pdf(upload)
    finally:
        await upload.close()


def print_chunk(chunk: TextChunk) -> None:
    print(
        f"\nChunk {chunk.chunk_index} | page {chunk.page_number} | "
        f"{len(chunk.text)} characters"
    )
    print(chunk.text)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract a PDF and display its first three and final text chunks."
    )
    parser.add_argument("pdf", type=Path, help="path to a PDF file")
    args = parser.parse_args()

    if not args.pdf.is_file():
        parser.error(f"PDF file not found: {args.pdf}")

    try:
        document = asyncio.run(extract_pdf(args.pdf))
        chunks = chunk_document(document)
    except (OSError, DocumentUploadError, ValueError) as error:
        print(f"Unable to process PDF: {error}", file=sys.stderr)
        return 1

    print(f"Total chunks: {len(chunks)}")
    print("\nFirst three chunks:")
    for chunk in chunks[:3]:
        print_chunk(chunk)

    print("\nLast chunk:")
    print_chunk(chunks[-1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
