"""
app/user.py
DocSense — User Q&A UI
Multi-turn conversational interface with source citations and confidence scores.

Run with:
    streamlit run app/user.py
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.core import config  # noqa — ensures dirs created
from app.core import vector_store as vs
from app.core.qa_chain import build_chain, build_memory, answer_question
from app.core.chat_history import (
    load_session,
    save_session,
    list_sessions,
    delete_session,
    clear_all_sessions,
)
from langchain_core.messages import HumanMessage, AIMessage

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocSense",
    page_icon="app/assets/icons/chat.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    [data-testid="stSidebar"] {
        background: #0f1117;
        border-right: 1px solid #1e2130;
    }
    [data-testid="stSidebar"] * { color: #e0e6f0 !important; }

    .main .block-container {
        background: #111827;
        padding-top: 2rem;
        max-width: 860px;
    }
    body, .stApp { background-color: #111827; color: #e0e6f0; }
    h1, h2, h3, h4 { color: #e0e6f0 !important; }

    /* Chat bubbles */
    .msg-user {
        background: linear-gradient(135deg, #1e3a5f, #1e40af);
        border-radius: 16px 16px 4px 16px;
        padding: 0.85rem 1.1rem;
        margin: 0.6rem 0;
        color: #e0e6f0;
        max-width: 85%;
        margin-left: auto;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    .msg-assistant {
        background: #1a2235;
        border: 1px solid #243050;
        border-radius: 16px 16px 16px 4px;
        padding: 0.85rem 1.1rem;
        margin: 0.6rem 0;
        color: #e0e6f0;
        max-width: 92%;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    .msg-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .label-user { color: #60a5fa; }
    .label-assistant { color: #a78bfa; }

    /* Source cards */
    .source-card {
        background: #0f172a;
        border: 1px solid #1e3a5f;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.875rem;
    }
    .source-filename { font-weight: 600; color: #60a5fa; margin-bottom: 0.3rem; }
    .source-excerpt  { color: #94a3b8; font-size: 0.82rem; font-style: italic; }

    /* Confidence bar */
    .conf-bar-bg {
        background: #1e293b;
        border-radius: 20px;
        height: 8px;
        width: 100%;
        margin: 4px 0 8px 0;
    }
    .conf-bar-fill { height: 8px; border-radius: 20px; }
    .conf-label { font-size: 0.78rem; color: #94a3b8; }

    /* Inputs */
    .stTextInput input {
        background: #1e293b !important;
        color: #e0e6f0 !important;
        border-color: #334155 !important;
        border-radius: 10px !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        color: white !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Session state init ────────────────────────────────────────────────────────
def _init_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = load_session(st.session_state.session_id)
    if "memory" not in st.session_state:
        # memory is a plain list of LangChain message objects
        st.session_state.memory = build_memory()
        # Replay history into memory so LLM has context on reload
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.session_state.memory.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                st.session_state.memory.append(AIMessage(content=msg["content"]))
    if "chain" not in st.session_state:
        if vs.index_exists():
            try:
                st.session_state.chain = build_chain(st.session_state.memory)
            except Exception:
                st.session_state.chain = None
        else:
            st.session_state.chain = None


_init_state()


# ── Switch to a saved session ─────────────────────────────────────────────────
def _switch_session(session_id: str):
    save_session(st.session_state.session_id, st.session_state.messages)
    st.session_state.session_id = session_id
    st.session_state.messages = load_session(session_id)
    mem = build_memory()
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            mem.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            mem.append(AIMessage(content=msg["content"]))
    st.session_state.memory = mem
    if vs.index_exists():
        try:
            st.session_state.chain = build_chain(mem)
        except Exception:
            st.session_state.chain = None
    else:
        st.session_state.chain = None


# ── Sidebar — session management ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## DocSense")
    st.markdown("**Q&A Assistant**")
    st.divider()

    if st.button("New Conversation", use_container_width=True, key="new_conv"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        mem = build_memory()
        st.session_state.memory = mem
        if vs.index_exists():
            try:
                st.session_state.chain = build_chain(mem)
            except Exception:
                st.session_state.chain = None
        st.rerun()

    st.divider()
    st.markdown("**Past Conversations**")

    sessions = list_sessions()
    if sessions:
        for s in sessions[:10]:
            label = s["preview"] if s["preview"] else "(empty)"
            display = (label[:38] + "…") if len(label) > 38 else label
            is_active = s["id"] == st.session_state.session_id
            btn_label = f"> {display}" if is_active else display
            if st.button(btn_label, key=f"sess_{s['id']}", use_container_width=True):
                if not is_active:
                    _switch_session(s["id"])
                    st.rerun()
    else:
        st.markdown(
            "<span style='color:#64748b;font-size:0.85rem'>No past conversations</span>",
            unsafe_allow_html=True,
        )

    st.divider()
    if st.button("Clear All History", use_container_width=True, key="clear_hist"):
        clear_all_sessions()
        st.session_state.messages = []
        st.session_state.memory = build_memory()
        st.rerun()

    st.divider()
    if vs.index_exists():
        chunks = vs.get_all_chunks()
        st.markdown(
            f"<span style='color:#22c55e;font-size:0.8rem'>Index ready — {len(chunks)} chunks</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span style='color:#ef4444;font-size:0.8rem'>No index — open Admin UI to ingest documents</span>",
            unsafe_allow_html=True,
        )


# ── Main chat area ────────────────────────────────────────────────────────────
st.markdown("## Ask DocSense")
st.markdown("Ask any question — answers are grounded in your document base with source citations.")

if not vs.index_exists():
    st.warning(
        "No document index found. Open the Admin UI (`streamlit run app/admin.py`) to ingest documents first."
    )
elif st.session_state.chain is None:
    st.error("Could not initialise the QA chain. Check your OpenAI API key in `.env`.")
else:
    # ── Render conversation history ──────────────────────────────────────────
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="msg-user"><div class="msg-label label-user">You</div>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        elif msg["role"] == "assistant":
            st.markdown(
                f'<div class="msg-assistant"><div class="msg-label label-assistant">DocSense</div>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            if msg.get("sources"):
                with st.expander("Sources & Confidence", expanded=False):
                    for i, src in enumerate(msg["sources"]):
                        score = msg["scores"][i] if msg.get("scores") and i < len(msg["scores"]) else None
                        score_html = ""
                        if score is not None:
                            color = "#22c55e" if score >= 70 else "#f59e0b" if score >= 40 else "#ef4444"
                            score_html = (
                                f'<div class="conf-label">Confidence: '
                                f'<strong style="color:{color}">{score:.1f}%</strong></div>'
                                f'<div class="conf-bar-bg">'
                                f'<div class="conf-bar-fill" style="width:{min(score,100)}%;'
                                f'background:linear-gradient(90deg,{color},{color}88);"></div></div>'
                            )
                        page_info = f" &mdash; Page {src['page']}" if src.get("page") not in [None, "—", ""] else ""
                        st.markdown(
                            f'<div class="source-card">'
                            f'<div class="source-filename">{src["filename"]}{page_info}</div>'
                            f'{score_html}'
                            f'<div class="source-excerpt">"{src["excerpt"]}..."</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

    # ── Question input form ──────────────────────────────────────────────────
    st.divider()
    with st.form("question_form", clear_on_submit=True):
        col_inp, col_btn = st.columns([5, 1])
        with col_inp:
            user_input = st.text_input(
                "Your question",
                placeholder="Ask anything about your documents...",
                label_visibility="collapsed",
                key="q_input",
            )
        with col_btn:
            submitted = st.form_submit_button("Ask", use_container_width=True)

    if submitted and user_input.strip():
        query = user_input.strip()
        st.session_state.messages.append({"role": "user", "content": query})

        with st.spinner("Thinking..."):
            try:
                result = answer_question(query, st.session_state.chain)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                        "scores": result["scores"],
                    }
                )
                save_session(st.session_state.session_id, st.session_state.messages)
            except Exception as exc:
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"Error: {exc}"}
                )
                save_session(st.session_state.session_id, st.session_state.messages)

        st.rerun()
