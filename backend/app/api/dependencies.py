from typing import Any

import instructor
from google.genai import types

from app.core.config import is_valid_configured_secret, settings
from app.services.ai_router import AIRouter, get_ai_router

_gemini_client: Any | None = None


def get_gemini_client() -> Any | None:
    """Dependency that returns the initialized Gemini instructor client."""
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client

    api_key = settings.GEMINI_API_KEY
    if not is_valid_configured_secret(api_key):
        return None

    try:
        # Initialize instructor with Gemini provider using google-genai
        model_ref = settings.GEMINI_MODEL
        if not model_ref.startswith("google/"):
            model_ref = f"google/{model_ref}"
        _gemini_client = instructor.from_provider(
            model=model_ref,
            api_key=api_key,
            http_options=types.HttpOptions(timeout=settings.GEMINI_TIMEOUT_MS),
        )
        return _gemini_client
    except Exception as e:  # noqa: BLE001
        print(f"[WARNING] Failed to initialize Gemini client in dependency: {e}")
        return None


def get_router_service() -> AIRouter:
    """FastAPI dependency returning the central AI orchestration router."""
    return get_ai_router()
