# DocSense

A RAG-based Q&A system that lets you ask questions about any document base.

## Quick Start

### 1. Set up the environment
```powershell
# Create virtual environment (already done if you cloned this repo)
python -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure your API key
Copy `.env.example` to `.env` and fill in your OpenAI API key:
```
OPENAI_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o
EMBEDDING_MODEL=text-embedding-3-small
```

### 3. Run the Admin UI (ingest documents first)
```powershell
streamlit run app/admin.py
```

### 4. Run the User UI (ask questions)
```powershell
streamlit run app/user.py
```

## Supported Document Types
PDF, DOCX, TXT, Markdown (.md), CSV

## Architecture
```
app/
  admin.py          — Admin UI: document ingestion + DB management
  user.py           — User UI: multi-turn Q&A chat
  core/
    config.py       — Loads .env settings
    document_loader.py  — Multi-format document loader
    chunker.py      — Text splitting (Recursive / Character)
    embeddings.py   — OpenAI embeddings wrapper
    vector_store.py — FAISS index CRUD + persistence
    qa_chain.py     — LangChain RAG chain (multi-turn memory)
    chat_history.py — JSON-based conversation persistence
vector_store/       — Persisted FAISS index (auto-created)
chat_history/       — Persisted conversation sessions (auto-created)
```

## Technology Stack
| Component | Technology |
|---|---|
| LLM | OpenAI (configurable via .env) |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | FAISS (local) |
| Framework | LangChain |
| Frontend | Streamlit |
