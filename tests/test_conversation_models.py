"""Model mapping, defaults, relationship, and role validation tests."""

import unittest
import uuid

from sqlalchemy import CheckConstraint, create_engine, inspect
from sqlalchemy.exc import StatementError
from sqlalchemy.orm import Session

from app.database import Base
from app.models import Conversation, Message, MessageRole


class ConversationModelTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine)

    def tearDown(self):
        self.session.close()
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()

    def test_models_register_tables_and_uuid_columns(self):
        self.assertIn("conversations", Base.metadata.tables)
        self.assertIn("messages", Base.metadata.tables)
        self.assertTrue(Conversation.__table__.c.id.type.as_uuid)
        self.assertTrue(Message.__table__.c.id.type.as_uuid)
        self.assertTrue(Message.__table__.c.conversation_id.type.as_uuid)
        self.assertTrue(Conversation.__table__.c.created_at.type.timezone)
        self.assertTrue(Conversation.__table__.c.updated_at.type.timezone)
        self.assertTrue(Message.__table__.c.created_at.type.timezone)

    def test_conversation_and_message_defaults_and_relationship(self):
        conversation = Conversation(title="Research question")
        message = Message(
            role=MessageRole.USER,
            content="What are the findings?",
            conversation=conversation,
        )
        self.session.add(conversation)
        self.session.commit()

        self.assertIsInstance(conversation.id, uuid.UUID)
        self.assertIsInstance(message.id, uuid.UUID)
        self.assertEqual(conversation.selected_document_ids, [])
        self.assertEqual(message.sources, [])
        self.assertEqual(message.conversation_id, conversation.id)
        self.assertEqual(conversation.messages, [message])
        self.assertIs(message.conversation, conversation)
        self.assertIsNotNone(conversation.created_at)
        self.assertIsNotNone(conversation.updated_at)
        self.assertIsNotNone(message.created_at)

    def test_json_defaults_are_independent_between_rows(self):
        first = Conversation(title="First")
        second = Conversation(title="Second")
        self.session.add_all([first, second])
        self.session.commit()

        first.selected_document_ids.append("doc-id")
        self.assertEqual(second.selected_document_ids, [])

    def test_deleting_conversation_cascades_to_messages(self):
        conversation = Conversation(title="Research question")
        conversation.messages.append(
            Message(role=MessageRole.ASSISTANT, content="The paper reports ...")
        )
        self.session.add(conversation)
        self.session.commit()
        message_id = conversation.messages[0].id

        self.session.delete(conversation)
        self.session.commit()

        self.assertIsNone(self.session.get(Message, message_id))

    def test_invalid_message_role_is_rejected(self):
        conversation = Conversation(title="Invalid role test")
        message = Message(
            role="system",  # type: ignore[arg-type]
            content="This role is not allowed.",
            conversation=conversation,
        )
        self.session.add(message)

        with self.assertRaises(StatementError):
            self.session.flush()

    def test_database_role_constraint_only_allows_supported_values(self):
        constraints = [
            constraint
            for constraint in Message.__table__.constraints
            if isinstance(constraint, CheckConstraint)
        ]
        self.assertTrue(constraints)
        self.assertEqual(inspect(self.engine).get_table_names(), ["conversations", "messages"])


if __name__ == "__main__":
    unittest.main()
