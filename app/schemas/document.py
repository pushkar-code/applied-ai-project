"""Response schemas for uploaded research documents."""

from pydantic import BaseModel


class DocumentPage(BaseModel):
    page_number: int
    text: str


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    total_pages: int
    total_characters: int
    total_chunks: int | None
    indexed_chunks: int
    pages: list[DocumentPage]
    already_indexed: bool = False


class IndexedDocumentSummary(BaseModel):
    document_id: str
    filename: str
    indexed_chunk_count: int


class DocumentListResponse(BaseModel):
    documents: list[IndexedDocumentSummary]
    total: int


class DocumentDeletionResponse(BaseModel):
    message: str
    document_id: str
    deleted_chunks: int
