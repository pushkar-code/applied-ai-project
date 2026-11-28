"""HTTP API for the Applied AI Research Assistant."""

import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints, model_validator
from typing import Annotated
from starlette.concurrency import run_in_threadpool

from app.schemas.document import (
    DocumentDeletionResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.schemas.rag import AskResponse
from app.services.document_service import (
    DocumentUploadError,
    InvalidPDFError,
    PDFHasNoTextError,
    UploadTooLargeError,
    extract_uploaded_pdf,
)
from app.services.llm_service import generate_response
from app.services.embedding_service import EmbeddingServiceError
from app.services.indexing_service import index_document_unless_complete
from app.services.rag_service import answer_document_question
from app.services.vector_store import VectorStore, VectorStoreError


logging.basicConfig(level=logging.INFO)


NonEmptyQuestion = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DocumentId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
DocumentIds = Annotated[list[DocumentId], Field(min_length=1)]


class AskRequest(BaseModel):
    """Question submitted to the research assistant."""

    question: NonEmptyQuestion
    document_id: DocumentId | None = None
    document_ids: DocumentIds | None = None

    @model_validator(mode="after")
    def validate_document_selection(self):
        if self.document_id is not None and self.document_ids is not None:
            raise ValueError("Provide document_id or document_ids, not both.")
        return self


app = FastAPI(title="Applied AI Research Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "healthy"}


@app.get("/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    """Return one summary for each document represented in the vector index."""
    try:
        documents = VectorStore().list_document_summaries()
    except VectorStoreError:
        raise HTTPException(
            status_code=503,
            detail="Document listing is temporarily unavailable.",
        ) from None
    return DocumentListResponse(documents=documents, total=len(documents))


@app.delete(
    "/documents/{document_id}", response_model=DocumentDeletionResponse
)
def delete_document(document_id: DocumentId) -> DocumentDeletionResponse:
    """Delete the selected document's indexed chunks and their metadata."""
    try:
        deleted_chunks = VectorStore().delete_document(document_id)
    except VectorStoreError:
        raise HTTPException(
            status_code=503,
            detail="Document deletion is temporarily unavailable.",
        ) from None
    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DocumentDeletionResponse(
        message="Document deleted successfully.",
        document_id=document_id,
        deleted_chunks=deleted_chunks,
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict:
    """Answer generally or use document-filtered RAG when a document ID is supplied."""
    try:
        if request.document_ids is not None:
            return answer_document_question(
                request.question,
                document_ids=request.document_ids,
            )
        if request.document_id:
            return answer_document_question(request.question, request.document_id)
        generated = generate_response(request.question)
        return {
            **generated,
            "sources": [],
            "retrieval_metadata": {
                "candidates_retrieved": 0,
                "selected_after_reranking": 0,
            },
        }
    except RuntimeError:
        raise HTTPException(
            status_code=502,
            detail="The language model service could not complete the request.",
        ) from None
    except (EmbeddingServiceError, VectorStoreError):
        raise HTTPException(
            status_code=503,
            detail="Document retrieval is temporarily unavailable.",
        ) from None


@app.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Validate an uploaded PDF and return its extracted page text."""
    try:
        document = await extract_uploaded_pdf(file)
    except UploadTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from None
    except InvalidPDFError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except PDFHasNoTextError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except DocumentUploadError:
        raise HTTPException(
            status_code=500,
            detail="The uploaded document could not be processed.",
        ) from None

    try:
        indexed = await run_in_threadpool(index_document_unless_complete, document)
    except (EmbeddingServiceError, VectorStoreError, RuntimeError):
        raise HTTPException(
            status_code=503,
            detail="The PDF was extracted but could not be indexed for document questions.",
        ) from None

    return DocumentUploadResponse(
        document_id=indexed["document_id"],
        filename=indexed["filename"],
        total_pages=document.total_pages,
        total_characters=document.total_characters,
        total_chunks=indexed["total_chunks"],
        indexed_chunks=indexed["indexed_chunks"],
        pages=[{"page_number": page.page_number, "text": page.text} for page in document.pages],
        already_indexed=indexed["already_indexed"],
    )
