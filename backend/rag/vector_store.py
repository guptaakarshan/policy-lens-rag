"""Build a local, in-memory FAISS index."""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    """Embed the chunks and index their unit-normalized vectors in FAISS."""
    return FAISS.from_documents(chunks, embeddings, normalize_L2=True)
