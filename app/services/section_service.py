"""Conservative section-heading detection for extracted research-paper text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.document_service import ExtractedDocument


_NUMBERED_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)*\.?)[ \t]+(.{2,100}?)\s*$")
_REFERENCE_LABELS = {"references", "bibliography", "works cited", "literature cited"}
_KNOWN_UNNUMBERED = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "related works",
    "literature review",
    "literature survey",
    "materials and methods",
    "material and methods",
    "methods",
    "methodology",
    "experimental methods",
    "experiments",
    "experimental results",
    "results",
    "results and discussion",
    "results and discussions",
    "discussion",
    "general discussion",
    "conclusion",
    "conclusions",
    "limitations",
    "future work",
    "data availability statement",
    "author contributions",
    "funding",
    "conflict of interest",
    "conflicts of interest",
    "generative ai statement",
    "publisher's note",
    "publisher’s note",
    "ethics statement",
    "acknowledgments",
    "acknowledgements",
}
_ARTICLE_METADATA_LABELS = {
    "data availability statement",
    "author contributions",
    "funding",
    "conflict of interest",
    "conflicts of interest",
    "generative ai statement",
    "publisher's note",
    "publisher’s note",
    "ethics statement",
    "acknowledgments",
    "acknowledgements",
}
_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b", re.IGNORECASE)
_DOI = re.compile(r"\bdoi\s*[:.]\s*10\.\d{4,9}/", re.IGNORECASE)
_STRUCTURED_ABSTRACT = re.compile(
    r"^(introduction|background|objective|objectives|methods?|materials and methods|"
    r"results?(?: and discussion)?|findings|conclusions?)\s*:\s+\S",
    re.IGNORECASE,
)
_TABLE_LABELS = {
    "author",
    "authors",
    "dataset",
    "datasets",
    "dl model(s)",
    "model",
    "models",
    "evaluation protocol",
    "key performance",
    "performance metrics",
    "metrics",
}


@dataclass(frozen=True)
class SectionHeading:
    """A detected heading at an exact offset in an extracted page."""

    page_number: int
    start_char: int
    section_name: str


@dataclass(frozen=True)
class _TextLine:
    page_number: int
    start_char: int
    text: str


def detect_document_sections(document: ExtractedDocument) -> list[SectionHeading]:
    """Find likely section headings; require bibliography evidence for References."""
    lines = _document_lines(document)
    headings: list[SectionHeading] = []
    first_numbered_index = next(
        (index for index, line in enumerate(lines) if _parse_numbered_heading(line.text)),
        len(lines),
    )
    abstract_labels = [
        (index, _STRUCTURED_ABSTRACT.match(line.text))
        for index, line in enumerate(lines[:first_numbered_index])
    ]
    abstract_labels = [(index, match) for index, match in abstract_labels if match]
    if len({match.group(1).casefold() for _, match in abstract_labels}) >= 2:
        first_abstract_line = lines[abstract_labels[0][0]]
        headings.append(
            SectionHeading(
                first_abstract_line.page_number,
                first_abstract_line.start_char,
                "Abstract",
            )
        )

    for index, line in enumerate(lines):
        numbered = _parse_numbered_heading(line.text)
        if numbered:
            name, is_reference = numbered
            if is_reference and not _has_bibliography_after(lines, index):
                continue
            headings.append(SectionHeading(line.page_number, line.start_char, name))
            if is_reference:
                break
            continue

        plain_name = _plain_heading(line.text)
        if plain_name is None:
            continue
        if _normalise(plain_name) in _REFERENCE_LABELS:
            if _looks_like_table_column(lines, index):
                continue
            if not _has_bibliography_after(lines, index):
                continue
            plain_name = "References"
            headings.append(SectionHeading(line.page_number, line.start_char, plain_name))
            break
        headings.append(SectionHeading(line.page_number, line.start_char, plain_name))

    headings.sort(key=lambda heading: (heading.page_number, heading.start_char))
    if headings:
        first_page = document.pages[0]
        first_content_offset = len(first_page.text) - len(first_page.text.lstrip())
        first_heading = headings[0]
        if first_heading.page_number > first_page.page_number or first_heading.start_char > first_content_offset:
            headings.insert(
                0,
                SectionHeading(first_page.page_number, first_content_offset, "Front matter"),
            )
    return headings


def is_reference_section(section_name: str | None) -> bool:
    """Return whether a detected label identifies a bibliography section."""
    if not section_name:
        return False
    return _normalise(re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", section_name)) in _REFERENCE_LABELS


def is_front_matter_section(section_name: str | None) -> bool:
    """Identify title-page material before a paper's first detected section."""
    return bool(section_name and _normalise(section_name) == "front matter")


def is_article_metadata_section(section_name: str | None) -> bool:
    """Identify publication declarations that should not serve as study evidence."""
    return bool(section_name and _normalise(section_name) in _ARTICLE_METADATA_LABELS)


def is_non_evidence_section(section_name: str | None) -> bool:
    """Identify front/back matter and bibliography sections for evidence search."""
    return (
        is_front_matter_section(section_name)
        or is_reference_section(section_name)
        or is_article_metadata_section(section_name)
    )


def _document_lines(document: ExtractedDocument) -> list[_TextLine]:
    lines: list[_TextLine] = []
    for page in document.pages:
        offset = 0
        for raw_line in page.text.splitlines(keepends=True):
            content = raw_line.rstrip("\r\n")
            leading = len(content) - len(content.lstrip())
            if content.strip():
                lines.append(
                    _TextLine(
                        page_number=page.page_number,
                        start_char=offset + leading,
                        text=content.strip(),
                    )
                )
            offset += len(raw_line)
    return lines


def _parse_numbered_heading(line: str) -> tuple[str, bool] | None:
    match = _NUMBERED_HEADING.match(line)
    if not match:
        return None
    title = match.group(2).strip()
    if (
        not title
        or not title[0].isupper()
        or len(title.split()) > 10
        or title[-1:] in ".,:;!?"
    ):
        return None
    normalized = _normalise(title)
    if not normalized:
        return None
    if normalized in _REFERENCE_LABELS:
        return "References", True
    return title, False


def _plain_heading(line: str) -> str | None:
    normalized = _normalise(line)
    if normalized in _KNOWN_UNNUMBERED or normalized in _REFERENCE_LABELS:
        return line.strip()
    return None


def _looks_like_table_column(lines: list[_TextLine], index: int) -> bool:
    before = " ".join(item.text for item in lines[max(0, index - 3) : index]).casefold()
    after = {_normalise(item.text) for item in lines[index + 1 : index + 10]}
    has_table_caption = bool(re.search(r"\btable\s*(?:\d+|[ivxlcdm]+)\b", before))
    has_column_labels = len(after & _TABLE_LABELS) >= 2
    return has_table_caption and has_column_labels


def _has_bibliography_after(lines: list[_TextLine], index: int) -> bool:
    following = lines[index + 1 : index + 121]
    years = sum(bool(_YEAR.search(line.text)) for line in following)
    dois = sum(bool(_DOI.search(line.text)) for line in following)
    # Reference lists commonly span pages. A few date-like table cells alone
    # are insufficient; DOI evidence or a longer run of dated entries is needed.
    return (years >= 3 and dois >= 1) or years >= 7


def _normalise(value: str) -> str:
    return " ".join(value.casefold().split()).rstrip(":.")
