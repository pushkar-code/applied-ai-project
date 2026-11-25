"""HTTP API for the Applied AI Research Assistant."""

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, StringConstraints
from typing import Annotated

from app.schemas.document import DocumentUploadResponse
from app.services.document_service import (
    DocumentUploadError,
    InvalidPDFError,
    PDFHasNoTextError,
    UploadTooLargeError,
    extract_uploaded_pdf,
)
from app.services.llm_service import generate_response


NonEmptyQuestion = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AskRequest(BaseModel):
    """Question submitted to the research assistant."""

    question: NonEmptyQuestion


class AskResponse(BaseModel):
    """Answer and the provider/model that generated it."""

    answer: str
    provider: str
    model: str


app = FastAPI(title="Applied AI Research Assistant")


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "healthy"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict[str, str]:
    """Generate an answer through the existing provider-independent service."""
    try:
        return generate_response(request.question)
    except RuntimeError:
        raise HTTPException(
            status_code=502,
            detail="The language model service could not complete the request.",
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

    return DocumentUploadResponse(
        filename=document.filename,
        total_pages=document.total_pages,
        total_characters=document.total_characters,
        pages=[{"page_number": page.page_number, "text": page.text} for page in document.pages],
    )
