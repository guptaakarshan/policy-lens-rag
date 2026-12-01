"""Streamlit interface for single-document policy Q&A."""

import hashlib
import re

import streamlit as st
from openai import OpenAIError

from backend.config import SECTION_AWARE_CHUNKING, has_openai_api_key
from backend.rag.chunking import ChunkingResult, ChunkingSettings
from backend.rag.rag_chain import SourceExcerpt, answer_question, index_document, retrieve_for_answer
from backend.rag.reranker import RerankingResult


def markdown_text(text: str) -> str:
    """Render model and document text as readable prose without active markup."""
    return re.sub(r"([\\`*_{}\[\]<>()#+.!|>~$&-])", r"\\\1", text)


def render_result(answer: str, sources: list[SourceExcerpt]) -> None:
    """Show the answer and only the excerpts cited by its numbered references."""
    st.subheader("Answer")
    st.markdown(markdown_text(answer))

    cited_numbers = {int(number) for number in re.findall(r"\[([0-9]+)\]", answer)}
    cited_sources = [
        (number, source)
        for number, source in enumerate(sources, 1)
        if number in cited_numbers
    ]
    if cited_sources:
        st.subheader("Cited sources")
        for number, source in cited_sources:
            with st.container(border=True):
                st.markdown(f"**\\[{number}\\] {markdown_text(source.location)}**")
                st.markdown(markdown_text(source.text))


def render_chunking_details(result: ChunkingResult) -> None:
    """Show diagnostics on demand without cluttering the Q&A screen."""
    with st.expander("Chunking details"):
        count = len(result.chunks)
        average = sum(len(chunk.page_content) for chunk in result.chunks) / max(count, 1)
        st.write(f"Detected sections: {len(result.headings)} · Chunks: {count} · Average: {average:.0f} characters")
        st.write(f"Fallback used: {'Yes' if result.fallback_used else 'No'}")
        if result.headings:
            st.write("Detected section hierarchy")
            st.text("\n".join("  " * (len(path) - 1) + path[-1] for path in result.hierarchy))
        if result.removed:
            st.write("Removed from indexing")
            st.dataframe(
                [{"Type": line.kind, "Text": line.text, "Page": line.page} for line in result.removed],
                hide_index=True,
            )
        if result.chunks:
            selection = st.selectbox("Inspect chunk", range(count), format_func=lambda i: f"Chunk {i + 1}")
            chunk = result.chunks[selection]
            st.markdown(markdown_text(chunk.page_content))
            st.json(chunk.metadata)


def render_retrieval_details(result: RerankingResult) -> None:
    """Display retrieval ranks, scores and reranker timing on demand."""
    with st.expander("Retrieval details"):
        if result.status.startswith("RRF fallback"):
            st.warning(result.status)
        else:
            st.write(f"Reranking: {result.status}")
        st.caption(f"Reranking latency: {result.latency_ms:.1f} ms")
        if result.candidates:
            st.dataframe([
                {
                    "Final rank": rank,
                    "RRF rank": row.rrf_rank,
                    "RRF score": row.rrf_score,
                    "Cross-encoder score": row.cross_encoder_score,
                    "Sent to answer model": rank <= result.limit,
                    "Chunk ID": row.document.id,
                    "Heading": " > ".join(row.document.metadata.get("heading_hierarchy", [])),
                }
                for rank, row in enumerate(result.candidates, 1)
            ], hide_index=True)


def main() -> None:
    """Render the upload, indexing, question and citation views."""
    st.set_page_config(page_title="Policy Document Q&A", layout="centered")
    st.title("Policy Document Q&A")
    strategy = st.sidebar.radio(
        "Chunking strategy",
        ("Normal Recursive Chunking", "Section-Aware Recursive Chunking"),
        index=int(SECTION_AWARE_CHUNKING),
    )
    settings = ChunkingSettings(section_aware=strategy == "Section-Aware Recursive Chunking")
    if not has_openai_api_key():
        st.info("Set OPENAI_API_KEY in your terminal or in the project's .env file.")
        return

    uploaded = st.file_uploader("Upload a policy document", type=["pdf", "txt"])
    if uploaded is None:
        st.session_state.pop("policy_index", None)
        return

    content = uploaded.getvalue()
    document_key = (uploaded.name, hashlib.sha256(content).hexdigest(), settings)
    state = st.session_state.get("policy_index")
    if state and (state["key"] != document_key or "index" not in state):
        st.session_state.pop("policy_index")
        state = None

    if state is None:
        if not st.button("Prepare document", type="primary"):
            return
        try:
            with st.spinner("Preparing your document..."):
                index, details = index_document(uploaded.name, content, settings)
        except ValueError as exc:
            st.error(str(exc))
            return
        except OpenAIError:
            st.error("Couldn't prepare the document. Check your OpenAI settings and try again.")
            return
        state = {"key": document_key, "index": index, "details": details}
        st.session_state.policy_index = state

    st.caption("Document ready")
    with st.form("question_form", border=False):
        question = st.text_input("Your question", max_chars=2000)
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        state.pop("result", None)
        state.pop("retrieval", None)
        if not question.strip():
            st.info("Enter a question.")
        else:
            try:
                with st.spinner("Finding an answer..."):
                    retrieval = retrieve_for_answer(question.strip(), state["index"])
                    state["retrieval"] = retrieval
                    state["result"] = answer_question(question.strip(), state["index"], retrieval=retrieval)
            except OpenAIError:
                st.error("Couldn't answer right now. Check your OpenAI settings and try again.")

    if "result" in state:
        render_result(*state["result"])
    if "retrieval" in state:
        render_retrieval_details(state["retrieval"])
    render_chunking_details(state["details"])


if __name__ == "__main__":
    main()
