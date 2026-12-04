"""Focused tests for database configuration and session lifecycle."""

import unittest
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import config, database


class DatabaseConfigurationTests(unittest.TestCase):
    def test_database_url_is_read_from_environment(self):
        expected_url = "postgresql+psycopg://user:password@localhost/db"
        with (
            patch("app.config.load_dotenv"),
            patch.dict("os.environ", {"DATABASE_URL": expected_url}),
        ):
            self.assertEqual(config.get_database_url(), expected_url)

    def test_missing_database_url_has_safe_error(self):
        with (
            patch("app.config.load_dotenv"),
            patch.dict("os.environ", {}, clear=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "DATABASE_URL is not configured"):
                config.get_database_url()

    def test_database_url_requires_psycopg_scheme(self):
        with (
            patch("app.config.load_dotenv"),
            patch.dict("os.environ", {"DATABASE_URL": "postgresql://user:secret@host/db"}),
        ):
            with self.assertRaisesRegex(ValueError, r"postgresql\+psycopg://") as error:
                config.get_database_url()
        self.assertNotIn("secret", str(error.exception))

    def test_session_factory_can_create_session_without_connecting(self):
        test_engine = create_engine("sqlite://")
        self.addCleanup(test_engine.dispose)

        session = database.SessionLocal(bind=test_engine)
        self.addCleanup(session.close)

        self.assertIsInstance(session, Session)
        self.assertIs(session.get_bind(), test_engine)

    def test_get_db_closes_session_after_dependency_finishes(self):
        fake_session = MagicMock()
        with (
            patch("app.database.engine", object()),
            patch("app.database.SessionLocal", return_value=fake_session),
        ):
            dependency = database.get_db()
            self.assertIs(next(dependency), fake_session)
            with self.assertRaises(StopIteration):
                next(dependency)

        fake_session.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
