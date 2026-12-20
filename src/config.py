"""Central configuration: paths, constants and environment validation."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PDF_PATH = BASE_DIR / "documents" / "hr_policy.pdf"
DB_DIR = BASE_DIR / "database"
COLLECTION_NAME = "hr_policy"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DOCUMENT_TITLE = "BLDE Revised HR Policy"
SECTION_NAME = "Leave Policy"

TOP_K = 3
MAX_REVISIONS = 2

# Chunk sizes are approximate token counts (see chunking.estimate_tokens).
CHUNK_TARGET_TOKENS = 500
CHUNK_MAX_TOKENS = 600
CHUNK_OVERLAP_TOKENS = 75

ABSTENTION = "This information is not available in the provided document."


class ConfigError(Exception):
    """Raised when required configuration is missing."""


class DocumentNotFoundError(Exception):
    """Raised when the policy PDF is missing."""


def get_groq_settings() -> tuple[str, str]:
    """Return (api_key, model) or raise ConfigError. Never prints the key."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip()
    if not api_key or api_key == "your_groq_api_key":
        raise ConfigError(
            "GROQ_API_KEY is missing. Open the .env file in the project root and "
            "set GROQ_API_KEY=<your key> (get one at https://console.groq.com)."
        )
    if not model or model == "your_supported_groq_model":
        raise ConfigError(
            "GROQ_MODEL is missing. Set GROQ_MODEL in .env to a model listed at "
            "https://console.groq.com/docs/models."
        )
    return api_key, model
