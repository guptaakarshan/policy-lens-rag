"""Initialize the chat model used to answer policy questions."""

from langchain_openai import ChatOpenAI

from backend.config import CHAT_MODEL, MAX_OUTPUT_TOKENS, OPENAI_TIMEOUT_SECONDS


def create_llm() -> ChatOpenAI:
    """Create the configured chat model using the Responses API."""
    return ChatOpenAI(
        model=CHAT_MODEL,
        timeout=OPENAI_TIMEOUT_SECONDS,
        max_tokens=MAX_OUTPUT_TOKENS,
        use_responses_api=True,
        store=False,
    )
