"""Validation and compatibility tests for the /ask API request model."""

import unittest
import logging
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import AskRequest, app, ask
from app.database import Base, get_db
from app.models import Conversation, Message, MessageRole
from app.services import conversation_service
from app.services.vector_store import VectorStoreError
from app.services.document_service import ExtractedDocument, ExtractedPage


class AskAPITests(unittest.TestCase):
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

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.pop(get_db, None)
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()

    def _create_conversation(self, selected_document_ids=None):
        conversation = Conversation(
            title="Ask test",
            selected_document_ids=selected_document_ids or [],
        )
        with Session(self.engine) as session:
            session.add(conversation)
            session.commit()
            return str(conversation.id)

    def test_api_configures_info_logging_without_adding_duplicate_handlers(self):
        root_logger = logging.getLogger()
        handler_count = len(root_logger.handlers)

        logging.basicConfig(level=logging.INFO)

        self.assertEqual(root_logger.getEffectiveLevel(), logging.INFO)
        self.assertEqual(len(root_logger.handlers), handler_count)

    def test_upload_responses_mark_first_and_duplicate_uploads(self):
        document_id = "b" * 64
        extracted = ExtractedDocument(
            filename="paper.pdf",
            total_pages=1,
            total_characters=12,
            pages=[ExtractedPage(1, "Paper text.")],
            document_id=document_id,
        )
        first = {
            "document_id": document_id,
            "filename": "paper.pdf",
            "already_indexed": False,
            "total_chunks": 2,
            "indexed_chunks": 2,
        }
        duplicate = {
            "document_id": document_id,
            "filename": "paper.pdf",
            "already_indexed": True,
            "total_chunks": None,
            "indexed_chunks": 2,
        }
        with (
            patch("app.api.extract_uploaded_pdf", new=AsyncMock(return_value=extracted)),
            patch(
                "app.api.index_document_unless_complete", side_effect=[first, duplicate]
            ) as index,
        ):
            client = TestClient(app)
            first_response = client.post(
                "/documents/upload",
                files={"file": ("paper.pdf", b"pdf bytes", "application/pdf")},
            )
            duplicate_response = client.post(
                "/documents/upload",
                files={"file": ("paper.pdf", b"pdf bytes", "application/pdf")},
            )

        self.assertEqual(first_response.status_code, 200)
        self.assertFalse(first_response.json()["already_indexed"])
        self.assertEqual(first_response.json()["total_chunks"], 2)
        self.assertEqual(duplicate_response.status_code, 200)
        self.assertTrue(duplicate_response.json()["already_indexed"])
        self.assertEqual(duplicate_response.json()["total_chunks"], None)
        self.assertEqual(duplicate_response.json()["indexed_chunks"], 2)
        self.assertEqual(index.call_count, 2)

    def test_delete_document_returns_deleted_chunk_count(self):
        document_id = "d" * 64
        with patch("app.api.VectorStore") as vector_store:
            vector_store.return_value.delete_document.return_value = 3
            response = TestClient(app).delete(f"/documents/{document_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "message": "Document deleted successfully.",
            "document_id": document_id,
            "deleted_chunks": 3,
        })
        vector_store.return_value.delete_document.assert_called_once_with(document_id)

    def test_delete_nonexistent_document_returns_404(self):
        with patch("app.api.VectorStore") as vector_store:
            vector_store.return_value.delete_document.return_value = 0
            response = TestClient(app).delete(f"/documents/{'e' * 64}")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Document not found.")

    def test_delete_document_rejects_invalid_id(self):
        with patch("app.api.VectorStore") as vector_store:
            response = TestClient(app).delete("/documents/not-a-document-id")

        self.assertEqual(response.status_code, 422)
        vector_store.assert_not_called()

    def test_delete_from_empty_collection_returns_404(self):
        with patch("app.api.VectorStore") as vector_store:
            vector_store.return_value.delete_document.return_value = 0
            response = TestClient(app).delete(f"/documents/{'f' * 64}")

        self.assertEqual(response.status_code, 404)

    def test_delete_storage_error_returns_503(self):
        with patch("app.api.VectorStore") as vector_store:
            vector_store.return_value.delete_document.side_effect = VectorStoreError(
                "storage unavailable"
            )
            response = TestClient(app).delete(f"/documents/{'1' * 64}")

        self.assertEqual(response.status_code, 503)

    def test_document_listing_handles_empty_collection(self):
        with patch("app.api.VectorStore") as vector_store:
            vector_store.return_value.list_document_summaries.return_value = []
            response = TestClient(app).get("/documents")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"documents": [], "total": 0})

    def test_document_listing_returns_documents_and_total(self):
        with patch("app.api.VectorStore") as vector_store:
            vector_store.return_value.list_document_summaries.return_value = [{
                "document_id": "a" * 64,
                "filename": "paper.pdf",
                "indexed_chunk_count": 4,
            }]
            response = TestClient(app).get("/documents")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "documents": [{
                "document_id": "a" * 64,
                "filename": "paper.pdf",
                "indexed_chunk_count": 4,
            }],
            "total": 1,
        })

    def test_invalid_document_id_is_rejected(self):
        with self.assertRaises(ValidationError):
            AskRequest(question="What did the paper find?", document_id="not-a-document-id")
        response = TestClient(app).post(
            "/ask",
            json={"question": "What did the paper find?", "document_id": "invalid"},
        )
        self.assertEqual(response.status_code, 422)

    def test_missing_document_id_keeps_general_question_path(self):
        request = AskRequest(question="What is deep learning?")
        with (
            patch("app.api.generate_response", return_value={
                "answer": "General answer.", "provider": "Gemini", "model": "gemini-test"
            }) as generate,
            patch("app.api.answer_document_question") as rag,
        ):
            response = ask(request)
        generate.assert_called_once_with("What is deep learning?")
        rag.assert_not_called()
        self.assertEqual(response["sources"], [])

    def test_http_ask_uses_document_id_when_supplied(self):
        document_id = "c" * 64
        with patch("app.api.answer_document_question", return_value={
            "answer": "Paper answer [p. 1].",
            "provider": "Gemini",
            "model": "gemini-test",
            "sources": [],
            "retrieval_metadata": {
                "candidates_retrieved": 1,
                "selected_after_reranking": 1,
            },
        }) as rag:
            response = TestClient(app).post(
                "/ask",
                json={"question": "What did the paper find?", "document_id": document_id},
            )
        self.assertEqual(response.status_code, 200)
        rag.assert_called_once_with("What did the paper find?", document_id)

    def test_http_ask_routes_multiple_document_ids_to_rag(self):
        document_ids = ["a" * 64, "b" * 64]
        with patch("app.api.answer_document_question", return_value={
            "answer": "Grounded answer.",
            "provider": "Gemini",
            "model": "test-model",
            "sources": [],
            "retrieval_metadata": {
                "candidates_retrieved": 2,
                "selected_after_reranking": 2,
            },
        }) as rag:
            response = TestClient(app).post(
                "/ask",
                json={"question": "Compare the papers.", "document_ids": document_ids},
            )

        self.assertEqual(response.status_code, 200)
        rag.assert_called_once_with("Compare the papers.", document_ids=document_ids)

    def test_ask_rejects_empty_document_ids(self):
        response = TestClient(app).post(
            "/ask",
            json={"question": "What are the findings?", "document_ids": []},
        )
        self.assertEqual(response.status_code, 422)

    def test_ask_rejects_invalid_id_in_document_ids(self):
        response = TestClient(app).post(
            "/ask",
            json={"question": "What are the findings?", "document_ids": ["a" * 64, "invalid"]},
        )
        self.assertEqual(response.status_code, 422)

    def test_ask_rejects_both_single_and_multiple_document_ids(self):
        document_id = "a" * 64
        response = TestClient(app).post(
            "/ask",
            json={
                "question": "What are the findings?",
                "document_id": document_id,
                "document_ids": [document_id, "b" * 64],
            },
        )
        self.assertEqual(response.status_code, 422)

    def test_conversation_ask_persists_user_and_assistant_messages(self):
        document_id = "c" * 64
        conversation_id = self._create_conversation([document_id])
        original_updated_at = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with Session(self.engine) as session:
            conversation = session.get(Conversation, UUID(conversation_id))
            conversation.updated_at = original_updated_at
            session.commit()
        sources = [{
            "filename": "paper.pdf",
            "document_id": document_id,
            "page_number": 4,
            "chunk_id": f"{document_id}:2",
            "chunk_index": 2,
            "section_name": "Results",
            "excerpt": "Reported finding.",
        }]
        generated = {
            "answer": "Finding [Page 4].",
            "provider": "Groq",
            "model": "test-model",
            "sources": sources,
            "retrieval_metadata": {
                "candidates_retrieved": 2,
                "selected_after_reranking": 1,
            },
        }
        history_messages = [
            {"role": MessageRole.USER, "content": "Earlier question."},
            {"role": MessageRole.ASSISTANT, "content": "Earlier answer."},
        ]

        def generate_after_user_persisted(*args, **kwargs):
            with Session(self.engine) as session:
                persisted = session.scalars(
                    select(Message)
                    .where(Message.conversation_id == UUID(conversation_id))
                    .order_by(Message.created_at, Message.id)
                ).all()
            self.assertEqual(len(persisted), 1)
            self.assertEqual(persisted[0].role, MessageRole.USER)
            self.assertEqual(persisted[0].content, "What are its findings?")
            return generated

        with (
            patch(
                "app.api.answer_document_question",
                side_effect=generate_after_user_persisted,
            ) as rag,
            patch(
                "app.api.conversation_service.get_recent_messages",
                return_value=history_messages,
            ) as history,
        ):
            response = self.client.post(
                "/ask",
                json={"question": "What are its findings?", "conversation_id": conversation_id},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), generated)
        rag.assert_called_once_with(
            "What are its findings?",
            document_id,
            conversation_history=history_messages,
        )
        history.assert_called_once()
        with Session(self.engine) as session:
            messages = session.scalars(
                select(Message)
                .where(Message.conversation_id == UUID(conversation_id))
                .order_by(Message.created_at, Message.id)
            ).all()
        self.assertEqual(
            [message.role for message in messages],
            [MessageRole.USER, MessageRole.ASSISTANT],
        )
        self.assertEqual(messages[0].content, "What are its findings?")
        self.assertEqual(messages[1].content, "Finding [Page 4].")
        self.assertEqual(messages[1].provider, "Groq")
        self.assertEqual(messages[1].model, "test-model")
        self.assertEqual(messages[1].sources, sources)
        with Session(self.engine) as session:
            conversation = session.get(Conversation, UUID(conversation_id))
        self.assertGreater(
            conversation.updated_at.replace(tzinfo=timezone.utc), original_updated_at
        )

    def test_follow_up_passes_latest_six_messages_in_chronological_order_once(self):
        document_id = "e" * 64
        conversation_id = self._create_conversation([document_id])
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        with Session(self.engine) as session:
            session.add_all([
                Message(
                    conversation_id=UUID(conversation_id),
                    role=MessageRole.USER if index % 2 == 0 else MessageRole.ASSISTANT,
                    content=f"history-{index}",
                    created_at=start + timedelta(seconds=index),
                )
                for index in range(8)
            ])
            session.commit()

        generated = {
            "answer": "Follow-up answer [Page 1].",
            "provider": "Groq",
            "model": "test-model",
            "sources": [],
            "retrieval_metadata": {
                "candidates_retrieved": 1,
                "selected_after_reranking": 1,
            },
        }
        with (
            patch("app.api.answer_document_question", return_value=generated) as rag,
            patch(
                "app.api.conversation_service.get_recent_messages",
                wraps=conversation_service.get_recent_messages,
            ) as get_history,
        ):
            response = self.client.post(
                "/ask",
                json={"question": "What are its limits?", "conversation_id": conversation_id},
            )

        self.assertEqual(response.status_code, 200)
        history = rag.call_args.kwargs["conversation_history"]
        self.assertEqual(len(history), 6)
        self.assertEqual(
            [message["content"] for message in history],
            [f"history-{index}" for index in range(2, 8)],
        )
        self.assertEqual(
            [message["created_at"] for message in history],
            sorted(message["created_at"] for message in history),
        )
        get_history.assert_called_once()
        self.assertEqual(get_history.call_args.args[1], UUID(conversation_id))

    def test_conversation_without_documents_uses_general_generation(self):
        conversation_id = self._create_conversation()
        with (
            patch("app.api.generate_response", return_value={
                "answer": "General response.", "provider": "Gemini", "model": "gemini-test"
            }) as generate,
            patch("app.api.answer_document_question") as rag,
        ):
            response = self.client.post(
                "/ask",
                json={"question": "Explain the topic.", "conversation_id": conversation_id},
            )
        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with("Explain the topic.")
        rag.assert_not_called()

    def test_unknown_conversation_returns_404(self):
        missing_id = str(uuid4())
        response = self.client.post(
            "/ask",
            json={"question": "Question", "conversation_id": missing_id},
        )
        self.assertEqual(response.status_code, 404)
        with Session(self.engine) as session:
            self.assertEqual(session.scalars(select(Message)).all(), [])

    def test_conversation_request_rejects_request_document_selection(self):
        conversation_id = self._create_conversation()
        response = self.client.post(
            "/ask",
            json={
                "question": "Question",
                "conversation_id": conversation_id,
                "document_id": "a" * 64,
            },
        )
        self.assertEqual(response.status_code, 422)

    def test_generation_failure_keeps_only_user_message(self):
        conversation_id = self._create_conversation()
        with patch("app.api.generate_response", side_effect=RuntimeError("provider failed")):
            response = self.client.post(
                "/ask",
                json={"question": "Question", "conversation_id": conversation_id},
            )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"],
            "The language model service could not complete the request.",
        )
        with Session(self.engine) as session:
            messages = session.scalars(select(Message)).all()
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].role, MessageRole.USER)

    def test_request_without_conversation_keeps_legacy_response_and_skips_persistence(self):
        generated = {
            "answer": "General answer.",
            "provider": "Gemini",
            "model": "gemini-test",
        }
        with (
            patch("app.api.generate_response", return_value=generated) as generate,
            patch("app.api.conversation_service.get_recent_messages") as get_history,
            patch("app.api.conversation_service.add_message") as add_message,
        ):
            response = self.client.post("/ask", json={"question": "What is AI?"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            **generated,
            "sources": [],
            "retrieval_metadata": {
                "candidates_retrieved": 0,
                "selected_after_reranking": 0,
            },
        })
        generate.assert_called_once_with("What is AI?")
        get_history.assert_not_called()
        add_message.assert_not_called()

    def test_insufficient_context_answer_is_persisted(self):
        document_id = "d" * 64
        conversation_id = self._create_conversation([document_id])
        generated = {
            "answer": "## Insufficient information\n\nNo evidence.",
            "provider": None,
            "model": None,
            "sources": [],
            "retrieval_metadata": {
                "candidates_retrieved": 0,
                "selected_after_reranking": 0,
            },
        }
        with patch("app.api.answer_document_question", return_value=generated):
            response = self.client.post(
                "/ask",
                json={"question": "Question", "conversation_id": conversation_id},
            )
        self.assertEqual(response.status_code, 200)
        with Session(self.engine) as session:
            messages = session.scalars(
                select(Message).order_by(Message.created_at, Message.id)
            ).all()
        self.assertEqual(
            [message.role for message in messages],
            [MessageRole.USER, MessageRole.ASSISTANT],
        )
        self.assertIsNone(messages[1].provider)
        self.assertIsNone(messages[1].model)
        self.assertEqual(messages[1].sources, [])

    def test_database_write_failure_returns_503(self):
        class FailingSession(Session):
            rollback_called = False

            def commit(self):
                raise SQLAlchemyError("simulated database failure")

            def rollback(self):
                self.rollback_called = True
                super().rollback()

        conversation_id = self._create_conversation()
        failing_session = None

        def override_failing_db():
            nonlocal failing_session
            failing_session = FailingSession(bind=self.engine)
            try:
                yield failing_session
            finally:
                failing_session.close()

        app.dependency_overrides[get_db] = override_failing_db
        response = self.client.post(
            "/ask",
            json={"question": "Question", "conversation_id": conversation_id},
        )
        self.assertEqual(response.status_code, 503)
        self.assertTrue(failing_session.rollback_called)


if __name__ == "__main__":
    unittest.main()
