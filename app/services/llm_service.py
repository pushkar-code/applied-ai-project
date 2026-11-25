"""Provider-independent orchestration for cloud LLMs."""

from app.providers import gemini, groq_provider
from app.providers.errors import PermanentProviderError, ProviderError, RetryableProviderError


def generate_response(question: str) -> dict[str, str]:
    """Generate an answer with Gemini, using Groq for retryable Gemini failures."""
    try:
        return gemini.generate_response(question)
    except RetryableProviderError:
        try:
            return groq_provider.generate_response(question)
        except ProviderError as error:
            raise RuntimeError(
                f"Gemini was temporarily unavailable and Groq could not answer ({error})."
            ) from None
        except Exception:
            raise RuntimeError(
                "Gemini was temporarily unavailable and Groq could not answer."
            ) from None
    except PermanentProviderError as error:
        raise RuntimeError(f"Gemini could not answer ({error}).") from None
    except ProviderError as error:
        raise RuntimeError(f"Gemini could not answer ({error}).") from None
    except Exception:
        # Keep unexpected SDK and transport details (which could contain secrets)
        # out of the CLI output.
        raise RuntimeError("Gemini could not answer because of an unexpected error.") from None
