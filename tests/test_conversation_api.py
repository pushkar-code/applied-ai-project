"""HTTP tests for conversation CRUD using an isolated in-memory database."""

import unittest
from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import app
from app.database import Base, get_db
from app.models import Conversation, Message, MessageRole


class FailingCommitSession(Session):
    """Session that simulates a write failure and records rollback calls."""

    rollback_called = False

    def commit(self) -> None:
        raise SQLAlchemyError("simulated database failure")

    def rollback(self) -> None:
        self.rollback_called = True
        super().rollback()


class ConversationAPITests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)

        def override_get_db():
            with Session(self.engine) as session:
                yield session

        self.db_override = override_get_db
        app.dependency_overrides[get_db] = self.db_override
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.pop(get_db, None)
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()

    def _valid_document_id(self, character: str = "a") -> str:
        return character * 64

    def test_create_conversation_with_defaults(self):
        response = self.client.post("/conversations", json={})

        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertTrue(body["id"])
        self.assertEqual(body["title"], "New conversation")
        self.assertEqual(body["selected_document_ids"], [])
        self.assertIn("created_at", body)
        self.assertIn("updated_at", body)

    def test_create_conversation_with_title_and_documents(self):
        document_id = self._valid_document_id()
        response = self.client.post(
            "/conversations",
            json={"title": "  Skin lesion review  ", "selected_document_ids": [document_id]},
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["title"], "Skin lesion review")
        self.assertEqual(response.json()["selected_document_ids"], [document_id])

    def test_list_conversations_returns_summaries_newest_first(self):
        older = Conversation(
            title="Older",
            selected_document_ids=[],
            created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            updated_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )
        newer = Conversation(
            title="Newer",
            selected_document_ids=[],
            created_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
            updated_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
        )
        with Session(self.engine) as session:
            session.add_all([older, newer])
            session.commit()
            older_id, newer_id = str(older.id), str(newer.id)

        with Session(self.engine) as session:
            session.add(
                Message(
                    conversation_id=older.id,
                    role=MessageRole.USER,
                    content="Hidden in summaries",
                )
            )
            session.commit()

        response = self.client.get("/conversations")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["total"], 2)
        self.assertEqual([item["id"] for item in body["conversations"]], [newer_id, older_id])
        self.assertNotIn("messages", body["conversations"][0])
        self.assertNotIn("content", str(body))

    def test_retrieve_conversation_includes_chronological_messages(self):
        conversation_id = uuid4()
        with Session(self.engine) as session:
            conversation = Conversation(id=conversation_id, title="Ordered")
            conversation.messages.extend(
                [
                    Message(
                        id=uuid4(), role=MessageRole.ASSISTANT, content="Answer",
                        created_at=datetime(2025, 1, 2, tzinfo=timezone.utc),
                        provider="Groq", model="test-model", sources=[],
                    ),
                    Message(
                        id=uuid4(), role=MessageRole.USER, content="Question",
                        created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                        sources=[],
                    ),
                ]
            )
            session.add(conversation)
            session.commit()

        response = self.client.get(f"/conversations/{conversation_id}")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["id"], str(conversation_id))
        self.assertEqual([message["role"] for message in body["messages"]], ["user", "assistant"])
        self.assertEqual(body["messages"][1]["provider"], "Groq")

    def test_patch_updates_title_and_selected_documents(self):
        created = self.client.post("/conversations", json={"title": "Before"}).json()
        conversation_id = created["id"]
        original_updated_at = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with Session(self.engine) as session:
            conversation = session.get(Conversation, UUID(conversation_id))
            conversation.updated_at = original_updated_at
            session.commit()

        first_document = self._valid_document_id("b")
        second_document = self._valid_document_id("c")
        response = self.client.patch(
            f"/conversations/{conversation_id}",
            json={
                "title": "After",
                "selected_document_ids": [first_document, second_document],
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["title"], "After")
        self.assertEqual(body["selected_document_ids"], [first_document, second_document])
        self.assertGreater(
            datetime.fromisoformat(body["updated_at"]).replace(tzinfo=timezone.utc),
            original_updated_at,
        )

    def test_patch_changes_only_explicitly_supplied_field(self):
        document_id = self._valid_document_id("d")
        created = self.client.post(
            "/conversations", json={"title": "Keep", "selected_document_ids": [document_id]}
        ).json()

        response = self.client.patch(
            f"/conversations/{created['id']}", json={"title": "Changed"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["title"], "Changed")
        self.assertEqual(response.json()["selected_document_ids"], [document_id])

    def test_delete_conversation_cascades_to_messages(self):
        conversation_id = uuid4()
        with Session(self.engine) as session:
            conversation = Conversation(id=conversation_id, title="Delete me")
            conversation.messages.append(
                Message(role=MessageRole.USER, content="Delete this too")
            )
            session.add(conversation)
            session.commit()

        response = self.client.delete(f"/conversations/{conversation_id}")

        self.assertEqual(response.status_code, 204)
        with Session(self.engine) as session:
            message_count = session.scalar(select(func.count()).select_from(Message))
            self.assertEqual(message_count, 0)

    def test_unknown_conversation_returns_404_for_get_patch_and_delete(self):
        missing_id = uuid4()
        self.assertEqual(self.client.get(f"/conversations/{missing_id}").status_code, 404)
        self.assertEqual(
            self.client.patch(f"/conversations/{missing_id}", json={"title": "New"}).status_code,
            404,
        )
        self.assertEqual(self.client.delete(f"/conversations/{missing_id}").status_code, 404)

    def test_invalid_conversation_uuid_returns_422(self):
        self.assertEqual(self.client.get("/conversations/not-a-uuid").status_code, 422)
        self.assertEqual(self.client.patch("/conversations/not-a-uuid", json={}).status_code, 422)
        self.assertEqual(self.client.delete("/conversations/not-a-uuid").status_code, 422)

    def test_invalid_document_ids_return_422(self):
        invalid_id = "A" * 64
        create_response = self.client.post(
            "/conversations", json={"selected_document_ids": [invalid_id]}
        )
        created = self.client.post("/conversations", json={}).json()
        patch_response = self.client.patch(
            f"/conversations/{created['id']}",
            json={"selected_document_ids": [invalid_id]},
        )

        self.assertEqual(create_response.status_code, 422)
        self.assertEqual(patch_response.status_code, 422)

    def test_empty_titles_return_422(self):
        create_response = self.client.post("/conversations", json={"title": "  "})
        created = self.client.post("/conversations", json={}).json()
        patch_response = self.client.patch(
            f"/conversations/{created['id']}", json={"title": "\t "}
        )

        self.assertEqual(create_response.status_code, 422)
        self.assertEqual(patch_response.status_code, 422)

    def test_explicit_null_patch_fields_return_422(self):
        created = self.client.post("/conversations", json={}).json()
        response = self.client.patch(
            f"/conversations/{created['id']}", json={"selected_document_ids": None}
        )
        self.assertEqual(response.status_code, 422)

    def test_failed_write_rolls_back(self):
        failing_session = None

        def override_failing_db():
            nonlocal failing_session
            failing_session = FailingCommitSession(bind=self.engine)
            try:
                yield failing_session
            finally:
                failing_session.close()

        app.dependency_overrides[get_db] = override_failing_db
        response = self.client.post("/conversations", json={})

        self.assertEqual(response.status_code, 503)
        self.assertIsNotNone(failing_session)
        self.assertTrue(failing_session.rollback_called)
        with Session(self.engine) as session:
            count = session.scalar(select(func.count()).select_from(Conversation))
            self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
