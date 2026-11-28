"""Validation and compatibility tests for the /ask API request model."""

import unittest
import logging
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import AskRequest, app, ask
from app.services.vector_store import VectorStoreError
from app.services.document_service import ExtractedDocument, ExtractedPage


class AskAPITests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
