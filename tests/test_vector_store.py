"""Temporary-directory tests for persistent ChromaDB storage and retrieval."""

import gc
import tempfile
import unittest
from unittest.mock import patch

from app.config import JINA_EMBEDDING_DIMENSIONS, get_jina_embedding_model
from app.services.chunking_service import TextChunk
from app.services.embedding_service import EmbeddedChunk
from app.services.vector_store import (
    COLLECTION_NAME,
    DuplicateChunkError,
    INDEX_SCHEMA_VERSION,
    RetrievalResult,
    VectorStore,
    VectorStoreError,
    VectorStoreInputError,
    VectorStoreStaleIndexError,
)


def make_embedded(
    index: int,
    *,
    document_id: str = "paper-a",
    text: str | None = None,
    vector: list[float] | None = None,
    section_name: str | None = None,
) -> EmbeddedChunk:
    chunk = TextChunk(
        chunk_index=index,
        filename=f"{document_id}.pdf",
        page_number=index + 1,
        text=text or f"Research text {index}",
        start_char=10 * index,
        end_char=10 * index + 14,
        section_name=section_name,
    )
    values = vector or [0.0] * JINA_EMBEDDING_DIMENSIONS
    if vector is None:
        values[index] = 1.0
    return EmbeddedChunk(chunk, values, get_jina_embedding_model())


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = VectorStore(self.temp_dir.name)

    def test_successful_document_insertion(self):
        self.assertEqual(self.store.add_documents([make_embedded(0)], "paper-a"), 1)
        self.assertEqual(self.store.count_documents(), 1)

    def test_successful_similarity_search(self):
        chunks = [make_embedded(i) for i in range(3)]
        self.store.add_documents(chunks, "paper-a")
        results = self.store.search(chunks[1].embedding)
        self.assertTrue(results)
        self.assertIsInstance(results[0], RetrievalResult)
        self.assertEqual(results[0].chunk_index, 1)
        self.assertEqual(results[0].distance, 0.0)

    def test_metadata_and_document_text_are_preserved(self):
        chunk = make_embedded(4, section_name="Materials and methods")
        self.store.add_documents([chunk], "paper-z")
        results = self.store.search(chunk.embedding)
        self.assertEqual(results[0].text, chunk.chunk.text)
        self.assertEqual(results[0].filename, chunk.chunk.filename)
        self.assertEqual(results[0].page_number, chunk.chunk.page_number)
        self.assertEqual(results[0].chunk_index, chunk.chunk.chunk_index)
        self.assertEqual(results[0].document_id, "paper-z")
        self.assertEqual(results[0].start_char, chunk.chunk.start_char)
        self.assertEqual(results[0].end_char, chunk.chunk.end_char)
        self.assertEqual(results[0].section_name, chunk.chunk.section_name)
        raw = self.store._collection.get(ids=["paper-z:4"], include=["metadatas"])
        metadata = raw["metadatas"][0]
        self.assertEqual(metadata["start_char"], chunk.chunk.start_char)
        self.assertEqual(metadata["end_char"], chunk.chunk.end_char)
        self.assertEqual(metadata["embedding_model"], chunk.model)
        self.assertEqual(metadata["section_name"], "Materials and methods")
        self.assertEqual(metadata["section_schema_version"], INDEX_SCHEMA_VERSION)

    def test_collection_uses_cosine_distance_and_no_embedding_function(self):
        self.assertEqual(COLLECTION_NAME, "research_papers")
        self.assertEqual(self.store._collection.metadata["hnsw:space"], "cosine")
        self.assertIsNone(self.store._collection._embedding_function)

    def test_top_k_limits_result_count(self):
        chunks = [make_embedded(i) for i in range(4)]
        self.store.add_documents(chunks, "paper-a")
        self.assertEqual(len(self.store.search(chunks[0].embedding, top_k=2)), 2)

    def test_document_id_filter(self):
        first = make_embedded(0, document_id="one")
        second = make_embedded(1, document_id="two")
        self.store.add_documents([first], "one")
        self.store.add_documents([second], "two")
        results = self.store.search(first.embedding, document_id="two")
        self.assertEqual([result.document_id for result in results], ["two"])

    def test_multiple_document_ids_filter_uses_selected_documents(self):
        first = make_embedded(0, document_id="doc-a")
        second = make_embedded(0, document_id="doc-b")
        third = make_embedded(0, document_id="doc-c")
        self.store.add_documents([first], "doc-a")
        self.store.add_documents([second], "doc-b")
        self.store.add_documents([third], "doc-c")

        results = self.store.search(
            first.embedding,
            top_k=3,
            candidate_k=3,
            document_ids=["doc-a", "doc-c"],
            rerank=False,
        )

        self.assertEqual({result.document_id for result in results}, {"doc-a", "doc-c"})

    def test_exact_duplicate_chunk_id_is_skipped(self):
        chunk = make_embedded(0)
        self.assertEqual(self.store.add_documents([chunk], "paper-a"), 1)
        self.assertEqual(self.store.add_documents([chunk], "paper-a"), 0)
        self.assertEqual(self.store.count_documents(), 1)

    def test_conflicting_duplicate_chunk_id_is_rejected(self):
        self.store.add_documents([make_embedded(0)], "paper-a")
        changed = make_embedded(0, text="Different content")
        with self.assertRaises(DuplicateChunkError):
            self.store.add_documents([changed], "paper-a")

    def test_invalid_vector_dimensions_are_rejected(self):
        bad = make_embedded(0, vector=[0.0] * (JINA_EMBEDDING_DIMENSIONS - 1))
        with self.assertRaisesRegex(VectorStoreInputError, "expected 1024"):
            self.store.add_documents([bad], "paper-a")

    def test_search_on_empty_collection_returns_empty(self):
        self.assertEqual(self.store.search([0.0] * JINA_EMBEDDING_DIMENSIONS), [])

    def test_document_summaries_are_empty_for_empty_collection(self):
        self.assertEqual(self.store.list_document_summaries(), [])

    def test_document_summary_contains_indexed_document_metadata(self):
        self.store.add_documents([make_embedded(0, document_id="paper-a")], "paper-a")

        self.assertEqual(
            self.store.list_document_summaries(),
            [{
                "document_id": "paper-a",
                "filename": "paper-a.pdf",
                "indexed_chunk_count": 1,
            }],
        )

    def test_document_summaries_include_multiple_documents(self):
        self.store.add_documents([make_embedded(0, document_id="paper-b")], "paper-b")
        self.store.add_documents([make_embedded(0, document_id="paper-a")], "paper-a")

        self.assertEqual(
            [item["document_id"] for item in self.store.list_document_summaries()],
            ["paper-a", "paper-b"],
        )

    def test_multiple_chunks_are_aggregated_into_one_document_summary(self):
        chunks = [make_embedded(index, document_id="paper-a") for index in range(3)]
        self.store.add_documents(chunks, "paper-a")

        summaries = self.store.list_document_summaries()
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["indexed_chunk_count"], 3)

    def test_document_deletion_does_not_remove_other_documents(self):
        self.store.add_documents([make_embedded(0)], "paper-a")
        self.store.add_documents([make_embedded(0, document_id="paper-b")], "paper-b")
        self.assertEqual(self.store.delete_document("paper-a"), 1)
        self.assertEqual(self.store.list_documents(), ["paper-b"])
        self.assertEqual(self.store.count_documents(), 1)

    def test_multiple_documents_are_stored_independently(self):
        self.store.add_documents([make_embedded(0)], "paper-a")
        self.store.add_documents([make_embedded(0, document_id="paper-b")], "paper-b")
        self.assertEqual(self.store.list_documents(), ["paper-a", "paper-b"])
        self.assertEqual(self.store.count_documents(), 2)

    def test_persistence_after_client_restart(self):
        self.store.add_documents([make_embedded(0)], "paper-a")
        del self.store
        gc.collect()
        reopened = VectorStore(self.temp_dir.name)
        self.assertEqual(reopened.count_documents(), 1)
        self.assertEqual(reopened.list_documents(), ["paper-a"])

    def test_collection_count_tracks_insertions_and_deletions(self):
        self.assertEqual(self.store.count_documents(), 0)
        self.store.add_documents([make_embedded(0), make_embedded(1)], "paper-a")
        self.assertEqual(self.store.count_documents(), 2)
        self.store.delete_document("paper-a")
        self.assertEqual(self.store.count_documents(), 0)

    def test_wrong_model_is_rejected(self):
        embedded = make_embedded(0)
        incompatible = EmbeddedChunk(embedded.chunk, embedded.embedding, "other-model")
        with self.assertRaisesRegex(VectorStoreInputError, "expected"):
            self.store.add_documents([incompatible], "paper-a")

    def test_invalid_query_parameters_are_rejected(self):
        with self.assertRaises(VectorStoreInputError):
            self.store.search([0.0] * JINA_EMBEDDING_DIMENSIONS, top_k=0)
        with self.assertRaises(VectorStoreInputError):
            self.store.search([0.0, 1.0])

    def test_reference_chunks_are_not_added_by_default(self):
        body = make_embedded(0, section_name="Methods")
        reference = make_embedded(1, section_name="References")
        self.assertEqual(self.store.add_documents([body, reference], "paper-a"), 1)
        self.assertEqual(self.store.count_documents(), 1)

    def test_search_supports_section_filter_and_reference_exclusion(self):
        chunks = [
            make_embedded(0, section_name="Methods"),
            make_embedded(1, section_name="Results"),
            make_embedded(2, section_name="References"),
        ]
        self.store.add_documents(chunks, "paper-a", exclude_reference_sections=False)
        results = self.store.search(
            chunks[0].embedding,
            section_name="Methods",
            exclude_reference_sections=True,
        )
        self.assertTrue(results)
        self.assertTrue(all(result.section_name == "Methods" for result in results))
        unfiltered = self.store.search(chunks[2].embedding, exclude_reference_sections=False)
        self.assertEqual(unfiltered[0].section_name, "References")

    def test_reindex_replaces_only_the_selected_document(self):
        self.store.add_documents([make_embedded(0), make_embedded(1)], "paper-a")
        other = make_embedded(0, document_id="paper-b")
        self.store.add_documents([other], "paper-b")
        replacement = make_embedded(4, document_id="paper-a", section_name="Results")

        count = self.store.reindex_document([replacement], "paper-a")

        self.assertEqual(count, 1)
        self.assertEqual(self.store.count_document_vectors("paper-a"), 1)
        self.assertEqual(self.store.count_document_vectors("paper-b"), 1)
        self.assertEqual(self.store.list_documents(), ["paper-a", "paper-b"])
        self.assertEqual(self.store.search(replacement.embedding, document_id="paper-a")[0].chunk_index, 4)

    def test_reindex_marks_document_complete_only_after_commit(self):
        chunks = [make_embedded(0), make_embedded(1)]
        self.store.reindex_document(chunks, "paper-a")

        self.assertEqual(
            self.store.get_complete_document_summary("paper-a"),
            {
                "document_id": "paper-a",
                "filename": "paper-a.pdf",
                "indexed_chunk_count": 2,
            },
        )

    def test_uncommitted_or_partial_index_is_not_a_completed_document(self):
        self.store.add_documents([make_embedded(0)], "paper-a")
        self.assertIsNone(self.store.get_complete_document_summary("paper-a"))

        self.store.reindex_document([make_embedded(0), make_embedded(1)], "paper-a")
        self.store._collection.update(
            ids=["paper-a:1"],
            metadatas=[{
                **self.store._collection.get(ids=["paper-a:1"], include=["metadatas"])["metadatas"][0],
                "index_status": "pending",
            }],
        )
        self.assertIsNone(self.store.get_complete_document_summary("paper-a"))

    def test_failed_completion_commit_is_not_reported_as_indexed(self):
        with patch.object(
            self.store._collection, "update", side_effect=RuntimeError("commit failed")
        ):
            with self.assertRaisesRegex(VectorStoreError, "safely rebuild"):
                self.store.reindex_document([make_embedded(0)], "paper-a")

        self.assertIsNone(self.store.get_complete_document_summary("paper-a"))

    def test_reindex_removes_previously_indexed_reference_chunks(self):
        body = make_embedded(0, section_name="Discussion")
        reference = make_embedded(1, section_name="References")
        self.store.add_documents(
            [body, reference], "paper-a", exclude_reference_sections=False
        )
        self.assertEqual(self.store.count_documents(), 2)

        self.store.reindex_document([body, reference], "paper-a")

        self.assertEqual(self.store.count_documents(), 1)
        self.assertEqual(self.store.count_document_vectors("paper-a"), 1)

    def test_search_rejects_stale_records_until_selected_document_is_reindexed(self):
        self.store._collection.add(
            ids=["legacy:0"],
            documents=["Legacy chunk"],
            metadatas=[
                {
                    "document_id": "legacy",
                    "filename": "legacy.pdf",
                    "chunk_index": 0,
                    "page_number": 1,
                    "start_char": 0,
                    "end_char": 12,
                    "embedding_model": get_jina_embedding_model(),
                }
            ],
            embeddings=[[1.0] + [0.0] * (JINA_EMBEDDING_DIMENSIONS - 1)],
        )
        with self.assertRaisesRegex(VectorStoreStaleIndexError, "reindex_document"):
            self.store.search([1.0] + [0.0] * (JINA_EMBEDDING_DIMENSIONS - 1), document_id="legacy")

        self.store.reindex_document([make_embedded(0, document_id="legacy")], "legacy")
        self.assertEqual(
            len(self.store.search([1.0] + [0.0] * (JINA_EMBEDDING_DIMENSIONS - 1), document_id="legacy")),
            1,
        )

    def test_reranking_promotes_lexical_evidence_and_keeps_cosine_distance(self):
        semantic_neighbor = make_embedded(
            0,
            text="Skin lesion evaluation and image classification methods.",
            vector=[1.0] + [0.0] * (JINA_EMBEDDING_DIMENSIONS - 1),
            section_name="Results and discussion",
        )
        direct_evidence = make_embedded(
            1,
            text="The HAM10000 dataset was used for model training and evaluation.",
            vector=[0.0, 1.0] + [0.0] * (JINA_EMBEDDING_DIMENSIONS - 2),
            section_name="Dataset description",
        )
        self.store.add_documents([semantic_neighbor, direct_evidence], "paper-a")

        results = self.store.search(
            semantic_neighbor.embedding,
            top_k=2,
            candidate_k=15,
            document_id="paper-a",
            query_text="Which dataset was used?",
        )

        self.assertEqual(results[0].chunk_index, 1)
        self.assertGreater(results[0].distance, results[1].distance)
        self.assertIsNotNone(results[0].reranking_score)

    def test_reusable_vector_requires_exact_text_and_source_offsets(self):
        original = make_embedded(0, document_id="paper-a", section_name="Methods")
        self.store.add_documents([original], "paper-a")
        same_content_new_index = TextChunk(
            chunk_index=7,
            filename=original.chunk.filename,
            page_number=original.chunk.page_number,
            text=original.chunk.text,
            start_char=original.chunk.start_char,
            end_char=original.chunk.end_char,
            section_name="Preprocessing",
        )
        changed_content = TextChunk(
            chunk_index=8,
            filename=original.chunk.filename,
            page_number=original.chunk.page_number,
            text="Changed source text",
            start_char=original.chunk.start_char,
            end_char=original.chunk.end_char,
            section_name="Methods",
        )

        reused = self.store.get_reusable_embeddings(
            [same_content_new_index, changed_content], "paper-a"
        )

        self.assertEqual(list(reused), [7])
        self.assertEqual(reused[7], original.embedding)


if __name__ == "__main__":
    unittest.main()
