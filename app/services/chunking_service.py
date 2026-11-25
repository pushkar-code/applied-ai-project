"""Page-aware character chunking for extracted documents."""

from dataclasses import dataclass

from app.services.document_service import ExtractedDocument, ExtractedPage


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 150


@dataclass(frozen=True)
class TextChunk:
    """A text slice with its original document and page location."""

    chunk_index: int
    filename: str
    page_number: int
    text: str
    start_char: int
    end_char: int


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[TextChunk]:
    """Chunk each page independently and preserve original page offsets."""
    _validate_configuration(chunk_size, overlap)

    chunks: list[TextChunk] = []
    for page in document.pages:
        if not page.text.strip():
            continue
        chunks.extend(_chunk_page(document.filename, page, chunk_size, overlap, len(chunks)))
    return chunks


def _validate_configuration(chunk_size: int, overlap: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")


def _chunk_page(
    filename: str,
    page: ExtractedPage,
    chunk_size: int,
    overlap: int,
    first_index: int,
) -> list[TextChunk]:
    text = page.text
    page_chunks: list[TextChunk] = []
    start = 0

    while start < len(text):
        hard_end = min(start + chunk_size, len(text))
        end = _preferred_end(text, start, hard_end, chunk_size, overlap)
        if end <= start:
            raise RuntimeError("Chunking failed to make forward progress.")

        page_chunks.append(
            TextChunk(
                chunk_index=first_index + len(page_chunks),
                filename=filename,
                page_number=page.page_number,
                text=text[start:end],
                start_char=start,
                end_char=end,
            )
        )

        if end == len(text):
            break

        next_start = end - overlap
        if next_start <= start:
            raise RuntimeError("Chunking failed to make forward progress.")
        start = next_start

    return page_chunks


def _preferred_end(text: str, start: int, hard_end: int, chunk_size: int, overlap: int) -> int:
    """Use a nearby whitespace boundary when it preserves forward progress."""
    if hard_end == len(text):
        return hard_end

    minimum_end = start + max((chunk_size + 1) // 2, overlap + 1)
    for boundary in range(hard_end - 1, minimum_end - 2, -1):
        if text[boundary].isspace():
            return boundary + 1
    return hard_end
