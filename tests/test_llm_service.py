"""Tests for provider priority, fallback, and safe timing logs."""

import unittest
from unittest.mock import patch

from app.providers.errors import PermanentProviderError, RetryableProviderError
from app.services.llm_service import generate_response


class LLMServiceTests(unittest.TestCase):
    def test_groq_succeeds_without_calling_gemini(self):
        prompt = "PRIVATE PROMPT TEXT"
        answer = "PRIVATE GENERATED ANSWER"
        with (
            patch(
                "app.services.llm_service.groq_provider.generate_response",
                return_value={"answer": answer, "provider": "Groq", "model": "groq-model"},
            ) as groq,
            patch("app.services.llm_service.gemini.generate_response") as gemini,
            self.assertLogs("app.services.llm_service", level="INFO") as captured,
        ):
            result = generate_response(prompt)

        groq.assert_called_once_with(prompt)
        gemini.assert_not_called()
        self.assertEqual(result["provider"], "Groq")
        diagnostics = "\n".join(captured.output)
        self.assertIn("provider=Groq event=attempt_start", diagnostics)
        self.assertIn("provider=Groq event=attempt_complete elapsed_seconds=", diagnostics)
        self.assertIn("outcome=success", diagnostics)
        self.assertNotIn(prompt, diagnostics)
        self.assertNotIn(answer, diagnostics)

    def test_retryable_groq_failure_falls_back_to_gemini(self):
        prompt = "PRIVATE PROMPT TEXT"
        answer = "PRIVATE GENERATED ANSWER"
        with (
            patch(
                "app.services.llm_service.groq_provider.generate_response",
                side_effect=RetryableProviderError("private Groq detail"),
            ) as groq,
            patch(
                "app.services.llm_service.gemini.generate_response",
                return_value={"answer": answer, "provider": "Gemini", "model": "gemini-model"},
            ) as gemini,
            self.assertLogs("app.services.llm_service", level="INFO") as captured,
        ):
            result = generate_response(prompt)

        groq.assert_called_once_with(prompt)
        gemini.assert_called_once_with(prompt)
        self.assertEqual(result["provider"], "Gemini")
        diagnostics = "\n".join(captured.output)
        self.assertIn("provider=Groq event=attempt_start", diagnostics)
        self.assertIn("provider=Groq event=attempt_complete elapsed_seconds=", diagnostics)
        self.assertIn("outcome=retryable_error error_class=RetryableProviderError", diagnostics)
        self.assertIn("fallback from=Groq to=Gemini outcome=triggered", diagnostics)
        self.assertIn("provider=Gemini event=attempt_start", diagnostics)
        self.assertIn("provider=Gemini event=attempt_complete elapsed_seconds=", diagnostics)
        self.assertIn("outcome=success", diagnostics)
        self.assertNotIn(prompt, diagnostics)
        self.assertNotIn(answer, diagnostics)
        self.assertNotIn("private Groq detail", diagnostics)

    def test_both_providers_failing_raises_safely(self):
        prompt = "PRIVATE PROMPT TEXT"
        with (
            patch(
                "app.services.llm_service.groq_provider.generate_response",
                side_effect=RetryableProviderError("private Groq detail"),
            ) as groq,
            patch(
                "app.services.llm_service.gemini.generate_response",
                side_effect=RetryableProviderError("private Gemini detail"),
            ) as gemini,
        ):
            with self.assertRaisesRegex(RuntimeError, "Groq was temporarily unavailable"):
                generate_response(prompt)

        groq.assert_called_once_with(prompt)
        gemini.assert_called_once_with(prompt)

    def test_permanent_groq_failure_does_not_call_gemini(self):
        prompt = "PRIVATE PROMPT TEXT"
        with (
            patch(
                "app.services.llm_service.groq_provider.generate_response",
                side_effect=PermanentProviderError("private config detail"),
            ) as groq,
            patch("app.services.llm_service.gemini.generate_response") as gemini,
        ):
            with self.assertRaisesRegex(RuntimeError, "Groq could not answer"):
                generate_response(prompt)

        groq.assert_called_once_with(prompt)
        gemini.assert_not_called()


if __name__ == "__main__":
    unittest.main()
