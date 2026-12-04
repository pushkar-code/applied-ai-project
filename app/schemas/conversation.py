"""Request and response schemas for conversation management."""

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.models.message import MessageRole


DocumentId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ConversationCreateRequest(BaseModel):
    """Fields accepted when creating a conversation."""

    title: str = "New conversation"
    selected_document_ids: list[DocumentId] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Title must not be empty.")
        return normalized


class ConversationUpdateRequest(BaseModel):
    """Fields that may be changed on an existing conversation."""

    title: str | None = None
    selected_document_ids: list[DocumentId] | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return value
        normalized = value.strip()
        if not normalized:
            raise ValueError("Title must not be empty.")
        return normalized

    @model_validator(mode="after")
    def reject_explicit_nulls(self):
        for field_name in self.model_fields_set:
            if getattr(self, field_name) is None:
                raise ValueError(f"{field_name} must not be null when supplied.")
        return self


class ConversationSummaryResponse(BaseModel):
    """Conversation fields returned by create and list operations."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    selected_document_ids: list[str]
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummaryResponse]
    total: int


class MessageResponse(BaseModel):
    """Persisted user or assistant message."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    role: MessageRole
    content: str
    provider: str | None
    model: str | None
    sources: list[dict[str, Any]]
    created_at: datetime


class ConversationDetailResponse(ConversationSummaryResponse):
    """Conversation fields and its ordered messages."""

    messages: list[MessageResponse]
