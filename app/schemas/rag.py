"""Structured response schemas for grounded document questions."""

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    filename: str
    document_id: str
    page_number: int
    chunk_id: str
    chunk_index: int
    section_name: str | None = None
    excerpt: str


class RetrievalMetadata(BaseModel):
    candidates_retrieved: int
    selected_after_reranking: int


class AskResponse(BaseModel):
    answer: str
    provider: str | None = None
    model: str | None = None
    sources: list[SourceChunk] = Field(default_factory=list)
    retrieval_metadata: RetrievalMetadata = Field(
        default_factory=lambda: RetrievalMetadata(
            candidates_retrieved=0,
            selected_after_reranking=0,
        )
    )
