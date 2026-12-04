"""Shared application configuration."""

import os

from dotenv import load_dotenv


DEFAULT_JINA_EMBEDDING_MODEL = "jina-embeddings-v5-text-small"
JINA_EMBEDDING_MODEL_ENV = "JINA_EMBEDDING_MODEL"
JINA_EMBEDDING_DIMENSIONS = 1024
DATABASE_URL_ENV = "DATABASE_URL"

# Load .env for settings such as DATABASE_URL without exposing its value.
load_dotenv()
DATABASE_URL = os.getenv(DATABASE_URL_ENV)


def get_jina_embedding_model() -> str:
    """Read the model configured for both vector production and storage."""
    load_dotenv()
    model = os.getenv(JINA_EMBEDDING_MODEL_ENV, DEFAULT_JINA_EMBEDDING_MODEL).strip()
    if not model:
        raise ValueError(f"{JINA_EMBEDDING_MODEL_ENV} must not be empty.")
    return model


def get_database_url() -> str:
    """Return the configured PostgreSQL URL without including it in errors."""
    load_dotenv()
    database_url = os.getenv(DATABASE_URL_ENV, "").strip()
    if not database_url:
        raise RuntimeError(f"{DATABASE_URL_ENV} is not configured.")
    if not database_url.startswith("postgresql+psycopg://"):
        raise ValueError(
            f"{DATABASE_URL_ENV} must use the postgresql+psycopg:// scheme."
        )
    return database_url
