"""Database operations for persisted conversations and messages."""

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models import Conversation, Message, MessageRole
from app.models.conversation import utc_now


RECENT_MESSAGE_LIMIT = 6


def create_conversation(
    db: Session,
    *,
    title: str,
    selected_document_ids: list[str],
) -> Conversation:
    conversation = Conversation(
        title=title,
        selected_document_ids=list(selected_document_ids),
    )
    try:
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    except Exception:
        db.rollback()
        raise
    return conversation


def list_conversations(db: Session) -> list[Conversation]:
    statement = select(Conversation).order_by(
        Conversation.updated_at.desc(), Conversation.created_at.desc()
    )
    return list(db.scalars(statement).all())


def get_conversation(db: Session, conversation_id: UUID) -> Conversation | None:
    statement = (
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .options(selectinload(Conversation.messages))
    )
    conversation = db.scalar(statement)
    if conversation is not None:
        conversation.messages.sort(
            key=lambda message: (message.created_at, str(message.id))
        )
    return conversation


def add_message(
    db: Session,
    *,
    conversation_id: UUID,
    role: MessageRole,
    content: str,
    provider: str | None = None,
    model: str | None = None,
    sources: list[dict[str, object]] | None = None,
) -> Message | None:
    """Persist a conversation message; return None if its conversation is missing."""
    try:
        conversation = db.get(Conversation, conversation_id)
        if conversation is None:
            db.rollback()
            return None

        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            provider=provider,
            model=model,
            sources=list(sources) if sources is not None else [],
        )
        conversation.updated_at = utc_now()
        db.add(message)
        db.commit()
        db.refresh(message)
    except Exception:
        db.rollback()
        raise
    return message


def get_recent_messages(
    db: Session,
    conversation_id: UUID,
) -> list[dict[str, object]]:
    """Return at most the six newest messages in chronological order."""
    statement = (
        select(
            Message.role,
            Message.content,
            Message.provider,
            Message.model,
            Message.sources,
            Message.created_at,
        )
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(RECENT_MESSAGE_LIMIT)
    )
    try:
        rows = db.execute(statement).all()
    finally:
        # End the read transaction so this helper does not leave one open for
        # subsequent retrieval or model work in the same request.
        db.rollback()
    return [
        {
            "role": row.role,
            "content": row.content,
            "provider": row.provider,
            "model": row.model,
            "sources": row.sources,
            "created_at": row.created_at,
        }
        for row in reversed(rows)
    ]


def update_conversation(
    db: Session,
    conversation_id: UUID,
    updates: dict[str, Any],
) -> Conversation | None:
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        return None

    if "title" in updates:
        conversation.title = updates["title"]
    if "selected_document_ids" in updates:
        conversation.selected_document_ids = list(updates["selected_document_ids"])
    conversation.updated_at = utc_now()

    try:
        db.commit()
        db.refresh(conversation)
    except Exception:
        db.rollback()
        raise
    return conversation


def delete_conversation(db: Session, conversation_id: UUID) -> bool:
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        return False

    try:
        db.delete(conversation)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return True
