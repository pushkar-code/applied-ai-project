"""Shared application configuration for the Jina embedding contract."""

import os

from dotenv import load_dotenv


DEFAULT_JINA_EMBEDDING_MODEL = "jina-embeddings-v5-text-small"
JINA_EMBEDDING_MODEL_ENV = "JINA_EMBEDDING_MODEL"
JINA_EMBEDDING_DIMENSIONS = 1024


def get_jina_embedding_model() -> str:
    """Read the model configured for both vector production and storage."""
    load_dotenv()
    model = os.getenv(JINA_EMBEDDING_MODEL_ENV, DEFAULT_JINA_EMBEDDING_MODEL).strip()
    if not model:
        raise ValueError(f"{JINA_EMBEDDING_MODEL_ENV} must not be empty.")
    return model
