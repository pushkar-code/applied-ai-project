"""Response schemas for uploaded research documents."""

from pydantic import BaseModel


class DocumentPage(BaseModel):
    page_number: int
    text: str


class DocumentUploadResponse(BaseModel):
    filename: str
    total_pages: int
    total_characters: int
    pages: list[DocumentPage]
