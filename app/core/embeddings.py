"""
app/core/embeddings.py
Returns a configured OpenAI embeddings instance via LangChain.
Centralised so swapping providers only requires a change here + .env.
"""
from langchain_openai import OpenAIEmbeddings
from app.core.config import OPENAI_API_KEY, EMBEDDING_MODEL


def get_embeddings() -> OpenAIEmbeddings:
    """Return a configured OpenAIEmbeddings instance."""
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )
