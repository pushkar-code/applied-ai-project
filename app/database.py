"""Synchronous SQLAlchemy database foundation for FastAPI."""

from collections.abc import Generator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import DATABASE_URL, get_database_url


class Base(DeclarativeBase):
    """Base class for application ORM models."""


def _build_engine(database_url: str) -> Engine:
    """Create a pooled engine without opening a database connection."""
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_timeout=30,
        pool_recycle=1800,
    )


# Constructing an Engine does not connect to PostgreSQL. Keep the engine unset
# when DATABASE_URL is absent so importing the application remains possible.
engine: Engine | None = (
    _build_engine(DATABASE_URL)
    if DATABASE_URL and DATABASE_URL.startswith("postgresql+psycopg://")
    else None
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and always close it after the request."""
    if engine is None:
        # Also validate configuration and report a safe error without printing
        # the configured URL or its credentials.
        get_database_url()
        raise RuntimeError("Database engine is unavailable; restart the application.")

    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
