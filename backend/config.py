"""Configuration shared by the Streamlit app and the RAG pipeline."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
SECTION_AWARE_CHUNKING = True
PRESERVE_HEADING_HIERARCHY = True
RETRIEVAL_TOP_K = 4
RETRIEVAL_CANDIDATES = 12
RERANKING_ENABLED = True
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_BATCH_SIZE = 16
RERANKER_MAX_LENGTH = 512
RRF_RANK_CONSTANT = 60
# Optional cosine cutoff for the vector ranking. BM25 matches are still eligible.
RETRIEVAL_MIN_SIMILARITY: float | None = None
OPENAI_TIMEOUT_SECONDS = 45
MAX_OUTPUT_TOKENS = 600


def has_openai_api_key() -> bool:
    """Return whether OpenAI credentials are configured."""
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


# FastAPI settings
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_QUESTION_LENGTH = 4000
CORS_ORIGINS = tuple(
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
)
