"""Tests for upload-to-vector indexing orchestration."""

import unittest
import tempfile
from unittest.mock import patch

from app.config import JINA_EMBEDDING_DIMENSIONS, get_jina_embedding_model
from app.services.chunking_service import TextChunk
from app.services.document_service import ExtractedDocument, ExtractedPage
from app.services.embedding_service import EmbeddedChunk
from app.services.indexing_service import index_document, index_document_unless_complete
from app.services.vector_store import VectorStore


class FakeEmbedder:
    def __init__(self):
        self.chunks = None
        self.closed = False

    def embed_documents(self, chunks):
        self.chunks = list(chunks)
        return [object() for _ in chunks]

    def close(self):
        self.closed = True


class FakeVectorStore:
    def __init__(self):
        self.embedded = None
        self.document_id = None

    def reindex_document(self, embedded, document_id):
        self.embedded = list(embedded)
        self.document_id = document_id
        return len(embedded)


class IndexingServiceTests(unittest.TestCase):
    def make_document(self, document_id="b" * 64, filename="paper.pdf"):
        return ExtractedDocument(
            filename=filename,
            total_pages=1,
            total_characters=26,
            pages=[ExtractedPage(1, "Study methodology and results.")],
            document_id=document_id,
        )

    def test_extracted_document_is_chunked_embedded_and_indexed(self):
        document = ExtractedDocument(
            filename="paper.pdf",
            total_pages=1,
            total_characters=26,
            pages=[ExtractedPage(1, "Study methodology and results.")],
            document_id="b" * 64,
        )
        embedder = FakeEmbedder()
        store = FakeVectorStore()

        result = index_document(document, embedding_service=embedder, vector_store=store)

        self.assertEqual(result, {"total_chunks": 1, "indexed_chunks": 1})
        self.assertEqual(store.document_id, document.document_id)
        self.assertEqual(len(embedder.chunks), 1)
        self.assertEqual(len(store.embedded), 1)
        self.assertFalse(embedder.closed)  # caller supplied the embedder

    def test_first_upload_indexes_document(self):
        document = self.make_document()
        store = FakeVectorStore()
        store.get_complete_document_summary = lambda document_id: None

        with (
            patch("app.services.indexing_service.VectorStore", return_value=store),
            patch("app.services.indexing_service.index_document", return_value={
                "total_chunks": 2, "indexed_chunks": 2
            }) as index,
        ):
            result = index_document_unless_complete(document)

        self.assertFalse(result["already_indexed"])
        self.assertEqual(result["total_chunks"], 2)
        index.assert_called_once_with(document, vector_store=store)

    def test_duplicate_upload_skips_indexing_and_uses_existing_filename(self):
        document = self.make_document(filename="new-name.pdf")
        store = FakeVectorStore()
        store.get_complete_document_summary = lambda document_id: {
            "document_id": document_id,
            "filename": "existing-name.pdf",
            "indexed_chunk_count": 7,
        }

        with (
            patch("app.services.indexing_service.VectorStore", return_value=store),
            patch("app.services.indexing_service.index_document") as index,
        ):
            result = index_document_unless_complete(document)

        self.assertTrue(result["already_indexed"])
        self.assertEqual(result["filename"], "existing-name.pdf")
        self.assertEqual(result["indexed_chunks"], 7)
        self.assertIsNone(result["total_chunks"])
        index.assert_not_called()

    def test_duplicate_upload_leaves_existing_vectors_unchanged(self):
        document = self.make_document()
        duplicate = self.make_document(filename="renamed-copy.pdf")
        chunk = TextChunk(
            chunk_index=0,
            filename=document.filename,
            page_number=1,
            text="Study methodology and results.",
            start_char=0,
            end_char=31,
            section_name="Methods",
        )
        embedded = EmbeddedChunk(
            chunk,
            [1.0] + [0.0] * (JINA_EMBEDDING_DIMENSIONS - 1),
            get_jina_embedding_model(),
        )
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStore(directory)

            def index_once(loaded_document, *, vector_store):
                vector_store.reindex_document([embedded], loaded_document.document_id)
                return {"total_chunks": 1, "indexed_chunks": 1}

            with (
                patch("app.services.indexing_service.VectorStore", return_value=store),
                patch("app.services.indexing_service.index_document", side_effect=index_once) as index,
            ):
                first_result = index_document_unless_complete(document)
                before = store._collection.get(
                    include=["documents", "metadatas", "embeddings"]
                )
                duplicate_result = index_document_unless_complete(duplicate)
                after = store._collection.get(
                    include=["documents", "metadatas", "embeddings"]
                )

        self.assertFalse(first_result["already_indexed"])
        self.assertTrue(duplicate_result["already_indexed"])
        self.assertEqual(duplicate_result["filename"], document.filename)
        self.assertEqual(index.call_count, 1)
        self.assertEqual(before["ids"], after["ids"])
        self.assertEqual(before["documents"], after["documents"])
        self.assertEqual(before["metadatas"], after["metadatas"])
        self.assertEqual(before["embeddings"].tolist(), after["embeddings"].tolist())

    def test_different_document_ids_are_indexed_independently(self):
        first = self.make_document(document_id="a" * 64)
        second = self.make_document(document_id="c" * 64)
        store = FakeVectorStore()
        store.get_complete_document_summary = lambda document_id: None

        with (
            patch("app.services.indexing_service.VectorStore", return_value=store),
            patch("app.services.indexing_service.index_document", return_value={
                "total_chunks": 1, "indexed_chunks": 1
            }) as index,
        ):
            first_result = index_document_unless_complete(first)
            second_result = index_document_unless_complete(second)

        self.assertFalse(first_result["already_indexed"])
        self.assertFalse(second_result["already_indexed"])
        self.assertEqual(index.call_count, 2)

    def test_failed_indexing_is_not_reported_as_duplicate(self):
        document = self.make_document()
        store = FakeVectorStore()
        store.get_complete_document_summary = lambda document_id: None

        with (
            patch("app.services.indexing_service.VectorStore", return_value=store),
            patch("app.services.indexing_service.index_document", side_effect=RuntimeError("failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                index_document_unless_complete(document)


if __name__ == "__main__":
    unittest.main()
