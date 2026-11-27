"""Page-aware character chunking for extracted documents."""

from dataclasses import dataclass, replace
import re

from app.services.document_service import ExtractedDocument, ExtractedPage
from app.services.section_service import (
    SectionHeading,
    detect_document_sections,
    is_article_metadata_section,
    is_front_matter_section,
    is_reference_section,
)


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 150
_TABLE_CAPTION = re.compile(r"^\s*(?:table|tbl\.?)\s+(?:\d+|[ivxlcdm]+)\b", re.IGNORECASE)
_NUMERIC_TABLE_VALUE = re.compile(r"^\s*[([]?\s*[-+]?\d[\d,.%–—-]*\s*[)\]]?\s*$")


@dataclass(frozen=True)
class TextChunk:
    """A text slice with its original document and page location."""

    chunk_index: int
    filename: str
    page_number: int
    text: str
    start_char: int
    end_char: int
    section_name: str | None = None


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[TextChunk]:
    """Chunk each page independently and preserve original page offsets."""
    _validate_configuration(chunk_size, overlap)

    chunks: list[TextChunk] = []
    headings = detect_document_sections(document)
    for page in document.pages:
        if not page.text.strip():
            continue
        barriers = sorted(
            {
                heading.start_char
                for heading in headings
                if heading.page_number == page.page_number
                and 0 < heading.start_char < len(page.text)
                and (
                    is_reference_section(heading.section_name)
                    or is_article_metadata_section(heading.section_name)
                    or is_front_matter_section(heading.section_name)
                )
            }
        )
        offsets = [0, *barriers, len(page.text)]
        for segment_start, segment_end in zip(offsets, offsets[1:]):
            segment = ExtractedPage(
                page_number=page.page_number,
                text=page.text[segment_start:segment_end],
            )
            page_chunks = _chunk_page(
                document.filename,
                segment,
                chunk_size,
                overlap,
                len(chunks),
                original_offset=segment_start,
            )
            for chunk in page_chunks:
                section_name = _section_for_chunk(headings, chunk)
                chunks.append(replace(chunk, section_name=section_name))
    return chunks


def _section_for_chunk(
    headings: list[SectionHeading], chunk: TextChunk
) -> str | None:
    section_name: str | None = None
    for heading in headings:
        if heading.page_number < chunk.page_number or (
            heading.page_number == chunk.page_number
            and heading.start_char < chunk.end_char
        ):
            section_name = heading.section_name
        elif heading.page_number > chunk.page_number or heading.start_char > chunk.start_char:
            break
    if any(
        heading.page_number == chunk.page_number
        and is_reference_section(heading.section_name)
        and chunk.start_char < heading.start_char < chunk.end_char
        for heading in headings
    ):
        return "References"
    return section_name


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
    *,
    original_offset: int = 0,
) -> list[TextChunk]:
    text = page.text
    page_chunks: list[TextChunk] = []
    table_header_ranges = _table_header_ranges(text)
    start = 0

    while start < len(text):
        hard_end = min(start + chunk_size, len(text))
        end = _preferred_end(text, start, hard_end, chunk_size, overlap)
        for block_start, block_end in table_header_ranges:
            if block_start < end < block_end:
                minimum_end = start + max((chunk_size + 1) // 2, overlap + 1)
                end = block_start if block_start >= minimum_end else block_end
                break
        if end <= start:
            raise RuntimeError("Chunking failed to make forward progress.")

        page_chunks.append(
            TextChunk(
                chunk_index=first_index + len(page_chunks),
                filename=filename,
                page_number=page.page_number,
                text=text[start:end],
                start_char=original_offset + start,
                end_char=original_offset + end,
            )
        )

        if end == len(text):
            break

        next_start = end - overlap
        if next_start <= start:
            raise RuntimeError("Chunking failed to make forward progress.")
        start = next_start

    return page_chunks


def _table_header_ranges(text: str) -> list[tuple[int, int]]:
    """Protect a table caption and its following column labels from a chunk cut."""
    lines = text.splitlines(keepends=True)
    ranges: list[tuple[int, int]] = []
    offset = 0
    for index, raw_line in enumerate(lines):
        caption = raw_line.strip()
        line_start = offset
        offset += len(raw_line)
        if not _TABLE_CAPTION.match(caption):
            continue
        block_end = offset
        scanned = 0
        for following in lines[index + 1 : index + 21]:
            scanned += 1
            block_end += len(following)
            if _NUMERIC_TABLE_VALUE.match(following.strip()):
                break
        if scanned:
            ranges.append((line_start, block_end))
    return ranges


def _preferred_end(text: str, start: int, hard_end: int, chunk_size: int, overlap: int) -> int:
    """Use a nearby whitespace boundary when it preserves forward progress."""
    if hard_end == len(text):
        return hard_end

    minimum_end = start + max((chunk_size + 1) // 2, overlap + 1)
    for boundary in range(hard_end - 1, minimum_end - 2, -1):
        if text[boundary].isspace():
            return boundary + 1
    return hard_end
