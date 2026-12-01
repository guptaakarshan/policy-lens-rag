"""Initialize the embedding model used for documents and questions."""

from langchain_openai import OpenAIEmbeddings

from backend.config import EMBEDDING_MODEL, OPENAI_TIMEOUT_SECONDS


def create_embeddings() -> OpenAIEmbeddings:
    """Create an OpenAI embedding client with the configured model."""
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, request_timeout=OPENAI_TIMEOUT_SECONDS)
