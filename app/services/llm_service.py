"""Provider-independent orchestration for cloud LLMs."""

import logging
import time

from app.providers import gemini, groq_provider
from app.providers.errors import PermanentProviderError, ProviderError, RetryableProviderError


logger = logging.getLogger(__name__)


def generate_response(question: str) -> dict[str, str]:
    """Generate with Groq first, using Gemini after a retryable Groq failure."""
    started = time.monotonic()
    logger.info("LLM provider=Groq event=attempt_start")
    try:
        response = groq_provider.generate_response(question)
    except RetryableProviderError as error:
        logger.warning(
            "LLM provider=Groq event=attempt_complete elapsed_seconds=%.3f "
            "outcome=retryable_error error_class=%s",
            time.monotonic() - started,
            type(error).__name__,
        )
        logger.warning("LLM fallback from=Groq to=Gemini outcome=triggered")
        return _generate_with_gemini_fallback(question)
    except PermanentProviderError as error:
        logger.warning(
            "LLM provider=Groq event=attempt_complete elapsed_seconds=%.3f "
            "outcome=permanent_error error_class=%s",
            time.monotonic() - started,
            type(error).__name__,
        )
        raise RuntimeError(f"Groq could not answer ({error}).") from None
    except ProviderError as error:
        logger.warning(
            "LLM provider=Groq event=attempt_complete elapsed_seconds=%.3f "
            "outcome=error error_class=%s",
            time.monotonic() - started,
            type(error).__name__,
        )
        raise RuntimeError(f"Groq could not answer ({error}).") from None
    except Exception as error:
        logger.warning(
            "LLM provider=Groq event=attempt_complete elapsed_seconds=%.3f "
            "outcome=unexpected_error error_class=%s",
            time.monotonic() - started,
            type(error).__name__,
        )
        raise RuntimeError("Groq could not answer because of an unexpected error.") from None

    logger.info(
        "LLM provider=Groq event=attempt_complete elapsed_seconds=%.3f outcome=success",
        time.monotonic() - started,
    )
    return response


def _generate_with_gemini_fallback(question: str) -> dict[str, str]:
    """Attempt Gemini once after Groq has failed retryably."""
    started = time.monotonic()
    logger.info("LLM provider=Gemini event=attempt_start")
    try:
        response = gemini.generate_response(question)
    except ProviderError as error:
        logger.warning(
            "LLM provider=Gemini event=attempt_complete elapsed_seconds=%.3f "
            "outcome=error error_class=%s",
            time.monotonic() - started,
            type(error).__name__,
        )
        raise RuntimeError(
            f"Groq was temporarily unavailable and Gemini could not answer ({error})."
        ) from None
    except Exception as error:
        logger.warning(
            "LLM provider=Gemini event=attempt_complete elapsed_seconds=%.3f "
            "outcome=unexpected_error error_class=%s",
            time.monotonic() - started,
            type(error).__name__,
        )
        raise RuntimeError(
            "Groq was temporarily unavailable and Gemini could not answer."
        ) from None

    logger.info(
        "LLM provider=Gemini event=attempt_complete elapsed_seconds=%.3f outcome=success",
        time.monotonic() - started,
    )
    return response
