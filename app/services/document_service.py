"""In-memory PDF validation and text extraction."""

from dataclasses import dataclass
import hashlib

import pymupdf
from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool


MAX_UPLOAD_BYTES = 15 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024


class DocumentUploadError(Exception):
    """Base class for expected document upload failures."""


class UploadTooLargeError(DocumentUploadError):
    """Raised when an upload exceeds the configured size limit."""


class InvalidPDFError(DocumentUploadError):
    """Raised when the uploaded content is not a readable PDF."""


class PDFHasNoTextError(DocumentUploadError):
    """Raised when a valid PDF contains no extractable text."""


class PDFExtractionError(DocumentUploadError):
    """Raised when PDF text extraction fails unexpectedly."""


@dataclass
class ExtractedPage:
    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    filename: str
    total_pages: int
    total_characters: int
    pages: list[ExtractedPage]
    document_id: str = ""


async def extract_uploaded_pdf(upload: UploadFile) -> ExtractedDocument:
    """Read a bounded upload, close it, then extract PDF text in memory."""
    content_parts: list[bytes] = []
    total_bytes = 0
    try:
        while True:
            remaining_with_probe_byte = MAX_UPLOAD_BYTES + 1 - total_bytes
            chunk = await upload.read(min(READ_CHUNK_BYTES, remaining_with_probe_byte))
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise UploadTooLargeError("PDF exceeds the 15 MB upload limit.")
            content_parts.append(chunk)
    finally:
        await upload.close()

    pdf_bytes = b"".join(content_parts)
    filename = upload.filename or "uploaded.pdf"
    return await run_in_threadpool(_extract_pdf_bytes, pdf_bytes, filename)


def _extract_pdf_bytes(pdf_bytes: bytes, filename: str) -> ExtractedDocument:
    if not pdf_bytes:
        raise InvalidPDFError("The uploaded file is empty.")
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise InvalidPDFError("The uploaded content is not a PDF file.")

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        raise InvalidPDFError("The uploaded PDF is corrupted or unreadable.") from None

    try:
        with document:
            if not document.is_pdf or document.needs_pass:
                raise InvalidPDFError("The PDF is invalid or password-protected.")

            pages = [
                ExtractedPage(page_number=index, text=page.get_text("text"))
                for index, page in enumerate(document, start=1)
            ]
    except InvalidPDFError:
        raise
    except Exception:
        raise PDFExtractionError("The PDF is corrupted or could not be processed.") from None

    if not pages or not any(page.text.strip() for page in pages):
        raise PDFHasNoTextError("The PDF contains no extractable text.")

    return ExtractedDocument(
        filename=filename,
        total_pages=len(pages),
        total_characters=sum(len(page.text) for page in pages),
        pages=pages,
        document_id=hashlib.sha256(pdf_bytes).hexdigest(),
    )
