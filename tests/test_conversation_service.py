"""SQLite tests for conversation message persistence and history queries."""

import unittest
from datetime import datetime, timezone, timedelta
from uuid import uuid4

from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import Base
from app.models import Conversation, Message, MessageRole
from app.services.conversation_service import add_message, get_recent_messages


class FailingCommitSession(Session):
    rollback_called = False

    def commit(self) -> None:
        raise SQLAlchemyError("simulated write failure")

    def rollback(self) -> None:
        self.rollback_called = True
        super().rollback()


class ConversationMessageServiceTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine)
        self.conversation = Conversation(title="Test conversation")
        self.session.add(self.conversation)
        self.session.commit()

    def tearDown(self):
        self.session.close()
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()

    def test_persists_user_message(self):
        message = add_message(
            self.session,
            conversation_id=self.conversation.id,
            role=MessageRole.USER,
            content="What are its limitations?",
        )

        self.assertIsNotNone(message)
        self.assertEqual(message.role, MessageRole.USER)
        self.assertEqual(message.content, "What are its limitations?")
        self.assertIsNone(message.provider)
        self.assertIsNone(message.model)
        self.assertEqual(message.sources, [])
        self.assertEqual(message.conversation_id, self.conversation.id)

    def test_persists_assistant_metadata_and_sources(self):
        sources = [{"document_id": "a" * 64, "page_number": 3}]
        message = add_message(
            self.session,
            conversation_id=self.conversation.id,
            role=MessageRole.ASSISTANT,
            content="The paper reports these limitations [Page 3].",
            provider="Groq",
            model="test-model",
            sources=sources,
        )

        self.assertEqual(message.role, MessageRole.ASSISTANT)
        self.assertEqual(message.provider, "Groq")
        self.assertEqual(message.model, "test-model")
        self.assertEqual(message.sources, sources)
        self.assertIsNotNone(message.created_at)

    def _insert_timestamped_messages(self, count: int) -> list[str]:
        base = datetime(2025, 1, 1, tzinfo=timezone.utc)
        messages = [
            Message(
                conversation_id=self.conversation.id,
                role=MessageRole.USER if index % 2 == 0 else MessageRole.ASSISTANT,
                content=f"message-{index}",
                provider="Groq" if index % 2 else None,
                model="model" if index % 2 else None,
                sources=[{"index": index}],
                created_at=base + timedelta(seconds=index),
            )
            for index in range(count)
        ]
        self.session.add_all(messages)
        self.session.commit()
        return [message.content for message in messages]

    def test_recent_messages_returns_fewer_than_six_in_chronological_order(self):
        expected = self._insert_timestamped_messages(4)

        messages = get_recent_messages(self.session, self.conversation.id)

        self.assertEqual([message["content"] for message in messages], expected)
        self.assertEqual(messages[0]["role"], MessageRole.USER)
        self.assertIn("provider", messages[0])
        self.assertIn("model", messages[0])
        self.assertIn("sources", messages[0])
        self.assertIn("created_at", messages[0])

    def test_recent_messages_returns_exactly_six(self):
        expected = self._insert_timestamped_messages(6)

        messages = get_recent_messages(self.session, self.conversation.id)

        self.assertEqual([message["content"] for message in messages], expected)

    def test_recent_messages_returns_latest_six_in_chronological_order(self):
        self._insert_timestamped_messages(9)

        messages = get_recent_messages(self.session, self.conversation.id)

        self.assertEqual(
            [message["content"] for message in messages],
            [f"message-{index}" for index in range(3, 9)],
        )
        self.assertEqual(
            [message["created_at"] for message in messages],
            sorted(message["created_at"] for message in messages),
        )

    def test_message_write_updates_parent_timestamp(self):
        original_timestamp = datetime(2020, 1, 1, tzinfo=timezone.utc)
        self.conversation.updated_at = original_timestamp
        self.session.commit()

        add_message(
            self.session,
            conversation_id=self.conversation.id,
            role=MessageRole.USER,
            content="Update activity timestamp",
        )

        updated = self.session.get(Conversation, self.conversation.id)
        normalized_updated = updated.updated_at.replace(tzinfo=timezone.utc)
        self.assertGreater(normalized_updated, original_timestamp)

    def test_missing_conversation_returns_none_without_persisting(self):
        missing_id = uuid4()

        message = add_message(
            self.session,
            conversation_id=missing_id,
            role=MessageRole.USER,
            content="Unattached question",
        )

        self.assertIsNone(message)
        self.assertEqual(self.session.scalars(select(Message)).all(), [])

    def test_failed_write_rolls_back(self):
        failing_session = FailingCommitSession(bind=self.engine)

        with self.assertRaises(SQLAlchemyError):
            add_message(
                failing_session,
                conversation_id=self.conversation.id,
                role=MessageRole.USER,
                content="This write fails",
            )

        self.assertTrue(failing_session.rollback_called)
        failing_session.close()
        self.assertEqual(self.session.scalars(select(Message)).all(), [])


if __name__ == "__main__":
    unittest.main()
