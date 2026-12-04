"""HTTP routes for conversation management."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    ConversationUpdateRequest,
)
from app.services import conversation_service


router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post(
    "",
    response_model=ConversationSummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    request: ConversationCreateRequest,
    db: Session = Depends(get_db),
) -> ConversationSummaryResponse:
    try:
        return conversation_service.create_conversation(
            db,
            title=request.title,
            selected_document_ids=request.selected_document_ids,
        )
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation storage is temporarily unavailable.",
        ) from None


@router.get("", response_model=ConversationListResponse)
def list_conversations(db: Session = Depends(get_db)) -> ConversationListResponse:
    try:
        conversations = conversation_service.list_conversations(db)
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation storage is temporarily unavailable.",
        ) from None
    return ConversationListResponse(
        conversations=conversations,
        total=len(conversations),
    )


@router.get(
    "/{conversation_id}", response_model=ConversationDetailResponse
)
def retrieve_conversation(
    conversation_id: UUID,
    db: Session = Depends(get_db),
) -> ConversationDetailResponse:
    try:
        conversation = conversation_service.get_conversation(db, conversation_id)
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation storage is temporarily unavailable.",
        ) from None
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@router.patch(
    "/{conversation_id}", response_model=ConversationSummaryResponse
)
def patch_conversation(
    conversation_id: UUID,
    request: ConversationUpdateRequest,
    db: Session = Depends(get_db),
) -> ConversationSummaryResponse:
    try:
        conversation = conversation_service.update_conversation(
            db,
            conversation_id,
            request.model_dump(exclude_unset=True),
        )
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation storage is temporarily unavailable.",
        ) from None
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_conversation(
    conversation_id: UUID,
    db: Session = Depends(get_db),
) -> Response:
    try:
        deleted = conversation_service.delete_conversation(db, conversation_id)
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation storage is temporarily unavailable.",
        ) from None
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
