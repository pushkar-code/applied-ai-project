"""Jina AI embeddings for page-aware document chunks."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Sequence

import httpx
from dotenv import load_dotenv

from app.config import (
    DEFAULT_JINA_EMBEDDING_MODEL as DEFAULT_EMBEDDING_MODEL,
    JINA_EMBEDDING_DIMENSIONS as EMBEDDING_DIMENSIONS,
    JINA_EMBEDDING_MODEL_ENV as EMBEDDING_MODEL_ENV,
    get_jina_embedding_model,
)
from app.services.chunking_service import TextChunk


JINA_API_URL = "https://api.jina.ai/v1/embeddings"
EMBEDDING_BATCH_SIZE = 10
EMBEDDING_MAX_ATTEMPTS = 5
CHECKPOINT_DIRECTORY = Path(".embedding_checkpoints")
REQUEST_TIMEOUT = httpx.Timeout(30.0, connect=5.0)


class EmbeddingServiceError(Exception):
    """Base class for safe, actionable embedding failures."""


class EmbeddingConfigurationError(EmbeddingServiceError):
    """Raised when Jina configuration is unavailable or invalid."""


class EmbeddingAPIError(EmbeddingServiceError):
    """Raised when Jina rejects or cannot complete a request."""


class EmbeddingRateLimitError(EmbeddingAPIError):
    """Raised when a Jina rate limit remains after bounded retries."""


class EmbeddingAuthenticationError(EmbeddingAPIError):
    """Raised when Jina rejects the configured API key or permissions."""


class EmbeddingInvalidRequestError(EmbeddingAPIError):
    """Raised when Jina reports an invalid embedding request."""


class EmbeddingResponseError(EmbeddingServiceError):
    """Raised for malformed or unexpected Jina embedding responses."""


class EmbeddingCheckpointError(EmbeddingServiceError):
    """Raised when a checkpoint cannot be safely reused."""


@dataclass(frozen=True)
class EmbeddedChunk:
    """A source chunk and its Jina embedding."""

    chunk: TextChunk
    embedding: list[float]
    model: str


def get_embedding_model() -> str:
    """Return the configured Jina embedding model."""
    try:
        return get_jina_embedding_model()
    except ValueError as error:
        raise EmbeddingConfigurationError(str(error)) from None


class JinaEmbeddingService:
    """Call Jina's cloud API and checkpoint validated document batches locally."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        client: httpx.Client | None = None,
        checkpoint_dir: str | Path = CHECKPOINT_DIRECTORY,
        sleep: Callable[[float], None] = time.sleep,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        load_dotenv()
        configured_key = api_key if api_key is not None else os.getenv("JINA_API_KEY")
        if not configured_key or configured_key.strip() in {
            "your_jina_api_key",
            "your_key_here",
        }:
            raise EmbeddingConfigurationError("JINA_API_KEY is not configured.")
        self.model = model or get_embedding_model()
        if not self.model.strip():
            raise EmbeddingConfigurationError("JINA_EMBEDDING_MODEL must not be empty.")
        self._api_key = configured_key.strip()
        self._client = client or httpx.Client(timeout=REQUEST_TIMEOUT)
        self._owns_client = client is None
        self.checkpoint_dir = Path(checkpoint_dir)
        self._sleep = sleep
        self._random = random_value

    def __enter__(self) -> JinaEmbeddingService:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
            self._owns_client = False

    def embed_documents(self, chunks: Sequence[TextChunk]) -> list[EmbeddedChunk]:
        """Embed document chunks in batches of ten, resuming valid checkpoints."""
        if not chunks:
            return []

        checkpoint_path = self._checkpoint_path(chunks)
        cached = self._read_checkpoint(checkpoint_path, chunks)
        result: list[EmbeddedChunk | None] = [None] * len(chunks)
        for position, chunk in enumerate(chunks):
            vector = cached.get(position)
            if vector is not None:
                result[position] = EmbeddedChunk(chunk, vector, self.model)

        for batch_start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            positions = [
                position
                for position in range(batch_start, min(batch_start + EMBEDDING_BATCH_SIZE, len(chunks)))
                if result[position] is None
            ]
            if not positions:
                continue
            batch = [chunks[position] for position in positions]
            vectors = self._request_embeddings(
                [chunk.text for chunk in batch], task="retrieval.passage"
            )
            if len(vectors) != len(batch):
                raise EmbeddingResponseError(
                    f"Jina returned {len(vectors)} embeddings; expected {len(batch)}."
                )
            for position, chunk, vector in zip(positions, batch, vectors):
                result[position] = EmbeddedChunk(chunk, vector, self.model)
                cached[position] = vector
            self._write_checkpoint(checkpoint_path, chunks, cached)

        return [item for item in result if item is not None]

    def embed_query(self, query: str) -> list[float]:
        """Embed one retrieval query with the same model and dimensions."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty.")
        vectors = self._request_embeddings([query], task="retrieval.query")
        if len(vectors) != 1:
            raise EmbeddingResponseError(
                f"Jina returned {len(vectors)} embeddings; expected 1."
            )
        return vectors[0]

    def _request_embeddings(self, inputs: list[str], *, task: str) -> list[list[float]]:
        body = {
            "model": self.model,
            "input": inputs,
            "task": task,
            "dimensions": EMBEDDING_DIMENSIONS,
            "normalized": True,
            "embedding_type": "float",
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        for attempt in range(EMBEDDING_MAX_ATTEMPTS):
            try:
                response = self._client.post(
                    JINA_API_URL, headers=headers, json=body, timeout=REQUEST_TIMEOUT
                )
            except httpx.TimeoutException:
                if attempt + 1 == EMBEDDING_MAX_ATTEMPTS:
                    raise EmbeddingAPIError("Jina embedding request timed out after retries.") from None
                self._backoff(attempt)
                continue
            except httpx.TransportError:
                if attempt + 1 == EMBEDDING_MAX_ATTEMPTS:
                    raise EmbeddingAPIError("Jina embedding request failed due to a network error.") from None
                self._backoff(attempt)
                continue

            if response.status_code == 429:
                if attempt + 1 == EMBEDDING_MAX_ATTEMPTS:
                    raise EmbeddingRateLimitError(
                        "Jina rate limit persisted after 5 attempts; retry later."
                    )
                delay = _retry_after_seconds(response.headers.get("Retry-After"))
                self._sleep(delay if delay is not None else self._jittered_backoff(attempt))
                continue
            if response.status_code in (401, 403):
                raise EmbeddingAuthenticationError(
                    f"Jina authentication or permission failed (HTTP {response.status_code}); "
                    "check JINA_API_KEY and account access."
                )
            if response.status_code in (400, 422):
                raise EmbeddingInvalidRequestError(
                    f"Jina rejected the embedding request (HTTP {response.status_code}); "
                    "check model, task, dimensions, and input."
                )
            if response.is_error:
                raise EmbeddingAPIError(
                    f"Jina embedding request failed with HTTP {response.status_code}."
                )
            try:
                payload = response.json()
            except (ValueError, json.JSONDecodeError):
                raise EmbeddingResponseError("Jina returned invalid JSON.") from None
            return _parse_embeddings(payload, len(inputs))

        raise EmbeddingAPIError("Jina embedding request failed after retries.")

    def _backoff(self, attempt: int) -> None:
        self._sleep(self._jittered_backoff(attempt))

    def _jittered_backoff(self, attempt: int) -> float:
        return min((2**attempt) * (0.5 + self._random()), 30.0)

    def _checkpoint_path(self, chunks: Sequence[TextChunk]) -> Path:
        digest = hashlib.sha256()
        digest.update(self.model.encode("utf-8"))
        for chunk in chunks:
            digest.update(_chunk_fingerprint(chunk).encode("ascii"))
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", chunks[0].filename).strip("._") or "document"
        return self.checkpoint_dir / f"{slug[:80]}-{digest.hexdigest()[:16]}.jsonl"

    def _read_checkpoint(
        self, path: Path, chunks: Sequence[TextChunk]
    ) -> dict[int, list[float]]:
        if not path.exists():
            return {}
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            if not lines:
                raise EmbeddingCheckpointError("Embedding checkpoint is empty.")
            metadata = json.loads(lines[0])
            if (
                metadata.get("type") != "metadata"
                or metadata.get("provider") != "jina"
                or metadata.get("model") != self.model
                or metadata.get("dimensions") != EMBEDDING_DIMENSIONS
            ):
                raise EmbeddingCheckpointError(
                    "Embedding checkpoint provider, model, or dimensions do not match."
                )
            expected = {_chunk_fingerprint(chunk): index for index, chunk in enumerate(chunks)}
            cached: dict[int, list[float]] = {}
            for line in lines[1:]:
                record = json.loads(line)
                position = expected.get(record.get("chunk_fingerprint"))
                if position is None:
                    raise EmbeddingCheckpointError(
                        "Embedding checkpoint contains a chunk that does not match this document."
                    )
                if record.get("model") != self.model:
                    raise EmbeddingCheckpointError("Embedding checkpoint model does not match.")
                vector = _validate_vector(record.get("embedding"))
                if position in cached:
                    raise EmbeddingCheckpointError("Embedding checkpoint contains duplicate chunks.")
                cached[position] = vector
            return cached
        except EmbeddingCheckpointError:
            raise
        except (OSError, ValueError, TypeError, AttributeError):
            raise EmbeddingCheckpointError("Embedding checkpoint is malformed or unreadable.") from None

    def _write_checkpoint(
        self, path: Path, chunks: Sequence[TextChunk], vectors: dict[int, list[float]]
    ) -> None:
        metadata = {
            "type": "metadata",
            "provider": "jina",
            "model": self.model,
            "dimensions": EMBEDDING_DIMENSIONS,
        }
        records = [
            {
                "type": "embedding",
                "chunk_fingerprint": _chunk_fingerprint(chunks[position]),
                "chunk": {
                    "chunk_index": chunks[position].chunk_index,
                    "filename": chunks[position].filename,
                    "page_number": chunks[position].page_number,
                    "text": chunks[position].text,
                    "start_char": chunks[position].start_char,
                    "end_char": chunks[position].end_char,
                },
                "model": self.model,
                "embedding": vector,
            }
            for position, vector in sorted(vectors.items())
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, delete=False
            ) as temporary:
                temp_name = temporary.name
                os.chmod(temp_name, 0o600)
                temporary.write(json.dumps(metadata, separators=(",", ":")) + "\n")
                for record in records:
                    temporary.write(json.dumps(record, separators=(",", ":")) + "\n")
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temp_name, path)
            os.chmod(path, 0o600)
        except OSError:
            raise EmbeddingCheckpointError("Could not safely save the embedding checkpoint.") from None
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)


def _chunk_fingerprint(chunk: TextChunk) -> str:
    identity = {
        "chunk_index": chunk.chunk_index,
        "filename": chunk.filename,
        "page_number": chunk.page_number,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "text_sha256": hashlib.sha256(chunk.text.encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _parse_embeddings(payload: object, expected_count: int) -> list[list[float]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise EmbeddingResponseError("Jina response is missing its data array.")
    data = payload["data"]
    if len(data) != expected_count:
        raise EmbeddingResponseError(
            f"Jina returned {len(data)} embeddings; expected {expected_count}."
        )
    ordered: list[list[float] | None] = [None] * expected_count
    for item in data:
        if not isinstance(item, dict):
            raise EmbeddingResponseError("Jina returned an invalid embedding record.")
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < expected_count:
            raise EmbeddingResponseError("Jina returned an invalid embedding index.")
        if ordered[index] is not None:
            raise EmbeddingResponseError("Jina returned duplicate embedding indexes.")
        ordered[index] = _validate_vector(item.get("embedding"))
    if any(vector is None for vector in ordered):
        raise EmbeddingResponseError("Jina response omitted one or more embedding indexes.")
    return [vector for vector in ordered if vector is not None]


def _validate_vector(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != EMBEDDING_DIMENSIONS:
        size = len(value) if isinstance(value, list) else 0
        raise EmbeddingResponseError(
            f"Jina returned an embedding with {size} dimensions; expected {EMBEDDING_DIMENSIONS}."
        )
    try:
        vector = [float(item) for item in value]
    except (TypeError, ValueError, OverflowError):
        raise EmbeddingResponseError("Jina returned a non-numeric embedding value.") from None
    if not all(item == item and abs(item) != float("inf") for item in vector):
        raise EmbeddingResponseError("Jina returned a non-finite embedding value.")
    return vector


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        delay = float(value)
        return max(0.0, min(delay, 120.0))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, min((retry_at - datetime.now(timezone.utc)).total_seconds(), 120.0))
        except (TypeError, ValueError, OverflowError):
            return None
