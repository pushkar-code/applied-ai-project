"""Mocked unit tests for the Jina embedding service; no live calls are made."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx

from app.services.chunking_service import TextChunk
from app.services.embedding_service import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MAX_ATTEMPTS,
    EmbeddingAuthenticationError,
    EmbeddingCheckpointError,
    EmbeddingConfigurationError,
    EmbeddingInvalidRequestError,
    EmbeddingRateLimitError,
    EmbeddingResponseError,
    JinaEmbeddingService,
)


def make_chunk(index: int) -> TextChunk:
    return TextChunk(index, "research.pdf", index + 1, f"Chunk text {index}", 2, 15)


def payload(count: int, dimensions: int = EMBEDDING_DIMENSIONS, reverse: bool = False):
    data = [
        {"index": index, "embedding": [float(index + 1)] * dimensions, "object": "embedding"}
        for index in range(count)
    ]
    if reverse:
        data.reverse()
    return {"object": "list", "model": DEFAULT_EMBEDDING_MODEL, "data": data}


class JinaEmbeddingServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.env = patch.dict(os.environ, {"JINA_API_KEY": "test-secret"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.requests = []
        self.statuses = []
        self.retry_after = None

        def handler(request):
            body = json.loads(request.content)
            self.requests.append((request, body))
            status = self.statuses.pop(0) if self.statuses else 200
            headers = {"Retry-After": self.retry_after} if self.retry_after else {}
            if status == 200:
                return httpx.Response(status, json=payload(len(body["input"])), headers=headers)
            return httpx.Response(status, json={"message": "private provider details"}, headers=headers)

        self.client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(self.client.close)
        self.sleeps = []
        self.service = JinaEmbeddingService(
            client=self.client,
            checkpoint_dir=self.temp_dir.name,
            sleep=self.sleeps.append,
            random_value=lambda: 0.0,
        )

    def test_successful_document_embedding(self):
        embedded = self.service.embed_documents([make_chunk(0)])
        self.assertEqual(len(embedded), 1)
        self.assertEqual(embedded[0].chunk, make_chunk(0))
        self.assertEqual(embedded[0].model, DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(len(embedded[0].embedding), EMBEDDING_DIMENSIONS)

    def test_successful_query_embedding(self):
        vector = self.service.embed_query("What does this paper find?")
        self.assertEqual(len(vector), EMBEDDING_DIMENSIONS)
        self.assertEqual(self.requests[0][1]["input"], ["What does this paper find?"])

    def test_multiple_batches_of_ten(self):
        chunks = [make_chunk(index) for index in range(23)]
        embedded = self.service.embed_documents(chunks)
        self.assertEqual(len(embedded), len(chunks))
        self.assertEqual([len(body["input"]) for _, body in self.requests], [10, 10, 3])
        self.assertEqual(EMBEDDING_BATCH_SIZE, 10)

    def test_document_task_and_request_parameters(self):
        self.service.embed_documents([make_chunk(0)])
        request, body = self.requests[0]
        self.assertEqual(str(request.url), "https://api.jina.ai/v1/embeddings")
        self.assertEqual(request.headers["Authorization"], "Bearer test-secret")
        self.assertEqual(request.headers["Content-Type"], "application/json")
        self.assertEqual(request.headers["Accept"], "application/json")
        self.assertEqual(body["task"], "retrieval.passage")
        self.assertEqual(body["model"], DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(body["dimensions"], 1024)
        self.assertIs(body["normalized"], True)
        self.assertEqual(body["embedding_type"], "float")

    def test_query_task(self):
        self.service.embed_query("query")
        self.assertEqual(self.requests[0][1]["task"], "retrieval.query")

    def test_original_chunk_metadata_is_preserved(self):
        chunks = [make_chunk(0), make_chunk(1)]
        embedded = self.service.embed_documents(chunks)
        for item, source in zip(embedded, chunks):
            self.assertIs(item.chunk, source)
            self.assertEqual(item.chunk.filename, source.filename)
            self.assertEqual(item.chunk.chunk_index, source.chunk_index)
            self.assertEqual(item.chunk.page_number, source.page_number)
            self.assertEqual(item.chunk.start_char, source.start_char)
            self.assertEqual(item.chunk.end_char, source.end_char)

    def test_response_count_mismatch_is_rejected(self):
        self._use_payload(lambda n: payload(1))
        with self.assertRaisesRegex(EmbeddingResponseError, "expected 2"):
            self.service.embed_documents([make_chunk(0), make_chunk(1)])

    def test_incorrect_dimensions_are_rejected(self):
        self._use_payload(lambda n: payload(n, EMBEDDING_DIMENSIONS - 1))
        with self.assertRaisesRegex(EmbeddingResponseError, "expected 1024"):
            self.service.embed_documents([make_chunk(0)])

    def test_out_of_order_response_is_reordered_by_index(self):
        self._use_payload(lambda n: payload(n, reverse=True))
        embedded = self.service.embed_documents([make_chunk(0), make_chunk(1)])
        self.assertEqual(embedded[0].embedding[0], 1.0)
        self.assertEqual(embedded[1].embedding[0], 2.0)

    def test_429_retry_honors_retry_after(self):
        self.statuses = [429, 200]
        self.retry_after = "3"
        result = self.service.embed_documents([make_chunk(0)])
        self.assertEqual(len(result), 1)
        self.assertEqual(self.sleeps, [3.0])

    def test_429_retry_uses_jittered_exponential_backoff_without_header(self):
        self.statuses = [429, 200]
        self.retry_after = None
        self.service.embed_documents([make_chunk(0)])
        self.assertEqual(self.sleeps, [0.5])

    def test_retry_exhaustion_is_a_distinct_safe_error(self):
        self.statuses = [429] * EMBEDDING_MAX_ATTEMPTS
        with self.assertRaisesRegex(EmbeddingRateLimitError, "5 attempts"):
            self.service.embed_documents([make_chunk(0)])
        self.assertEqual(len(self.requests), EMBEDDING_MAX_ATTEMPTS)
        self.assertNotIn("test-secret", " ".join(str(item) for item in self.sleeps))

    def test_401_and_403_are_authentication_permission_errors(self):
        for status in (401, 403):
            with self.subTest(status=status):
                self.statuses = [status]
                with self.assertRaises(EmbeddingAuthenticationError) as raised:
                    self.service.embed_query("query")
                self.assertNotIn("private provider details", str(raised.exception))

    def test_invalid_request_has_a_useful_safe_error(self):
        self.statuses = [400]
        with self.assertRaises(EmbeddingInvalidRequestError) as raised:
            self.service.embed_query("query")
        self.assertIn("HTTP 400", str(raised.exception))
        self.assertNotIn("private provider details", str(raised.exception))

    def test_missing_api_key_is_rejected(self):
        with patch.dict(os.environ, {"JINA_API_KEY": ""}):
            with self.assertRaises(EmbeddingConfigurationError):
                JinaEmbeddingService(client=self.client, checkpoint_dir=self.temp_dir.name)

    def test_checkpoint_recovery_skips_successful_chunks(self):
        chunks = [make_chunk(0), make_chunk(1)]
        self.service.embed_documents(chunks)
        first_request_count = len(self.requests)
        second_service = JinaEmbeddingService(
            client=self.client,
            checkpoint_dir=self.temp_dir.name,
        )
        resumed = second_service.embed_documents(chunks)
        self.assertEqual(len(resumed), 2)
        self.assertEqual(len(self.requests), first_request_count)
        self.assertTrue(all(len(item.embedding) == 1024 for item in resumed))

    def test_checkpoint_rejects_other_model(self):
        chunks = [make_chunk(0)]
        path = self.service._checkpoint_path(chunks)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"type": "metadata", "provider": "voyage", "model": "voyage", "dimensions": 1024}) + "\n")
        with self.assertRaises(EmbeddingCheckpointError):
            self.service.embed_documents(chunks)

    def test_empty_documents_return_without_api_calls(self):
        self.assertEqual(self.service.embed_documents([]), [])
        self.assertEqual(self.requests, [])

    def test_empty_query_is_rejected_without_api_call(self):
        with self.assertRaises(ValueError):
            self.service.embed_query("  ")
        self.assertEqual(self.requests, [])

    def _use_payload(self, factory):
        self.client.close()

        def handler(request):
            body = json.loads(request.content)
            self.requests.append((request, body))
            return httpx.Response(200, json=factory(len(body["input"])))

        self.client = httpx.Client(transport=httpx.MockTransport(handler))
        self.service = JinaEmbeddingService(
            client=self.client,
            checkpoint_dir=self.temp_dir.name,
            sleep=self.sleeps.append,
            random_value=lambda: 0.0,
        )


if __name__ == "__main__":
    unittest.main()
