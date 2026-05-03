"""
app/core/qa_chain.py
LangChain RAG chain with multi-turn conversation memory.
Built using LCEL (LangChain Expression Language) for compatibility
with langchain >= 0.3 which deprecated ConversationalRetrievalChain.

Returns answer, source citations, and normalized confidence scores.
"""
import math
from pathlib import Path
from typing import List, Dict, Any, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from app.core.config import OPENAI_API_KEY, LLM_MODEL
from app.core.vector_store import load_index, similarity_search_with_scores


# ── Score normalisation ──────────────────────────────────────────────────────

def _normalize_score(distance: float, scale: float = 2.0) -> float:
    """
    Convert a FAISS L2 distance to a 0–100 confidence percentage.
    Uses exponential decay: score = 100 * exp(-distance / scale).
    distance = 0 → 100%, larger distances → lower scores.
    """
    return round(100.0 * math.exp(-distance / scale), 1)


# ── Prompt template ──────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are DocSense, a helpful document-grounded assistant.

Guidelines for answering:
1. Primarily use the information contained in the document context provided below to answer questions.
2. If the user asks for a definition or explanation of a concept mentioned in the documents (like "what is deadlock"), you may use your general knowledge to explain it, but try to tie it back to the context if possible.
3. If the user asks for something specific (like code) that is not literally in the documents but is described or linked, summarize what the document says about it and explain that the exact content isn't available in the text.
4. If the question is completely unrelated to the documents, politely let the user know that the available documents don't cover that topic.

Document context:
{context}"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


# ── In-session memory (simple list of messages) ─────────────────────────────

def build_memory() -> List:
    """Return an empty chat history list (LangChain message objects)."""
    return []


# ── Chain builder ─────────────────────────────────────────────────────────────

def build_chain(memory: List, k: int = 5) -> Dict:
    """
    Build the LCEL RAG chain.
    Returns a dict with keys: 'chain', 'retriever', 'llm'.
    """
    store = load_index()
    if store is None:
        raise RuntimeError(
            "No vector index found. Please index documents in the Admin UI first."
        )

    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENAI_API_KEY,
        temperature=0,
    )

    retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    return {
        "chain_components": {
            "llm": llm,
            "retriever": retriever,
            "memory": memory,
        }
    }


# ── Answer function ───────────────────────────────────────────────────────────

def answer_question(
    query: str,
    chain: Dict,
) -> Dict[str, Any]:
    """
    Run the RAG chain for a user query using LCEL.

    Args:
        query: The user's question.
        chain: The chain dict returned by build_chain().

    Returns:
        {
            answer  (str)  : LLM answer text
            sources (list) : [{source, filename, page, excerpt}, ...]
            scores  (list) : normalized confidence 0-100% per source
        }
    """
    components = chain["chain_components"]
    llm = components["llm"]
    retriever = components["retriever"]
    memory: List = components["memory"]

    # 1. Retrieve relevant docs
    retrieved_docs: List[Document] = retriever.invoke(query)

    # 2. Also get scored results for confidence calculation
    scored: List[Tuple[Document, float]] = similarity_search_with_scores(query, k=len(retrieved_docs) or 5)

    # 3. Build context string
    context = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)

    # 4. Build the full prompt with history
    messages = _PROMPT.format_messages(
        context=context,
        chat_history=memory,
        question=query,
    )

    # 5. Call LLM
    response = llm.invoke(messages)
    answer: str = response.content

    # 6. Update in-memory history
    memory.append(HumanMessage(content=query))
    memory.append(AIMessage(content=answer))

    # 7. Build source citations with normalized scores — keep only the best match
    all_sources = []
    all_scores = []
    for i, doc in enumerate(retrieved_docs):
        src_path = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", doc.metadata.get("chunk_index", "—"))
        excerpt = doc.page_content[:300].strip()
        score = None
        if i < len(scored):
            _, dist = scored[i]
            score = _normalize_score(dist)
        all_sources.append(
            {
                "source": src_path,
                "filename": Path(src_path).name if src_path != "Unknown" else "Unknown",
                "page": page,
                "excerpt": excerpt,
                "score": score,
            }
        )
        all_scores.append(score)

    # Select the single highest-confidence source
    if all_sources:
        best_idx = max(
            range(len(all_scores)),
            key=lambda i: all_scores[i] if all_scores[i] is not None else -1,
        )
        top_source = [all_sources[best_idx]]
        top_score = [all_scores[best_idx]]
    else:
        top_source = []
        top_score = []

    return {
        "answer": answer,
        "sources": top_source,
        "scores": top_score,
    }
