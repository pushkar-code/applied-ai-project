"""Tests for Gemini timeout configuration and safe API error diagnostics."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from google.genai.errors import APIError

from app.providers.errors import PermanentProviderError, RetryableProviderError
from app.providers.gemini import GEMINI_HTTP_TIMEOUT_MS, generate_response


class GeminiProviderTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-gemini-key", "GEMINI_MODEL": "test-model"},
            clear=True,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.load_dotenv = patch("app.providers.gemini.load_dotenv")
        self.load_dotenv.start()
        self.addCleanup(self.load_dotenv.stop)

    def test_client_uses_supported_20_second_google_genai_timeout(self):
        client = MagicMock()
        client.models.generate_content.return_value = SimpleNamespace(text="answer")
        with patch("app.providers.gemini.genai.Client", return_value=client) as client_factory:
            response = generate_response("question")

        self.assertEqual(response["answer"], "answer")
        http_options = client_factory.call_args.kwargs["http_options"]
        self.assertEqual(http_options.timeout, GEMINI_HTTP_TIMEOUT_MS)
        self.assertEqual(http_options.timeout, 20_000)

    def test_http_errors_are_logged_safely_and_keep_classification(self):
        cases = (
            (429, RetryableProviderError, "http_429"),
            (503, RetryableProviderError, "http_503"),
            (400, PermanentProviderError, "http_other"),
        )
        for status, expected_error, category in cases:
            with self.subTest(status=status):
                client = MagicMock()
                client.models.generate_content.side_effect = APIError(
                    status,
                    {"error": {"message": "PRIVATE RESPONSE BODY", "status": "RESOURCE_EXHAUSTED"}},
                )
                with (
                    patch("app.providers.gemini.genai.Client", return_value=client),
                    self.assertLogs("app.providers.gemini", level="WARNING") as captured,
                ):
                    with self.assertRaises(expected_error):
                        generate_response("PRIVATE PROMPT")

                diagnostic = "\n".join(captured.output)
                self.assertIn(f"http_status={status}", diagnostic)
                self.assertIn("exception_class=APIError", diagnostic)
                self.assertIn(f"error_category={category}", diagnostic)
                self.assertNotIn("PRIVATE RESPONSE BODY", diagnostic)
                self.assertNotIn("PRIVATE PROMPT", diagnostic)
                self.assertNotIn("test-gemini-key", diagnostic)

    def test_httpx_timeout_is_classified_as_retryable(self):
        client = MagicMock()
        client.models.generate_content.side_effect = httpx.ReadTimeout("private timeout detail")
        with patch("app.providers.gemini.genai.Client", return_value=client):
            with self.assertRaises(RetryableProviderError):
                generate_response("PRIVATE PROMPT")



if __name__ == "__main__":
    unittest.main()
