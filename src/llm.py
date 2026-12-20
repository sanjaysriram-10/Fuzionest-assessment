"""Thin Groq wrapper with friendly error messages."""
from __future__ import annotations

from .config import get_groq_settings


class LLMError(Exception):
    """Raised for any failure while calling the LLM."""


class GroqLLM:
    def __init__(self, client=None, model: str | None = None) -> None:
        if client is None:
            from groq import Groq
            api_key, model = get_groq_settings()   # validates before any API call
            client = Groq(api_key=api_key)
        self.client = client
        self.model = model

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        import groq
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        try:
            resp = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}], **kwargs)
            return (resp.choices[0].message.content or "").strip()
        except groq.AuthenticationError:
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in .env.") from None
        except groq.RateLimitError:
            raise LLMError("Groq rate limit reached. Wait a minute and try again.") from None
        except groq.APIConnectionError:
            raise LLMError("Could not reach Groq. Check your internet connection.") from None
        except groq.APIStatusError as e:
            raise LLMError(f"Groq API error ({e.status_code}). The model name in GROQ_MODEL "
                           "may be unavailable - check the Groq models page.") from None
