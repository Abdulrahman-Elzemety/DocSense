"""
app/admin.py
DocSense — Admin UI
Streamlit entry point for document ingestion and vector database management.

Run with:
    streamlit run app/admin.py
"""
import sys
import os
from pathlib import Path

# Make sure project root is on the Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd

from app.core import config  # noqa — ensures dirs created
from app.core.document_loader import (
    load_documents,
    collect_files_from_folder,
    supported_extensions,
)
from app.core.chunker import chunk_documents, STRATEGY_LABELS
from app.core import vector_store as vs

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocSense Admin",
    page_icon="app/assets/icons/admin.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark sidebar */
    [data-testid="stSidebar"] {
        background: #0f1117;
        border-right: 1px solid #1e2130;
    }
    [data-testid="stSidebar"] * {
        color: #e0e6f0 !important;
    }

    /* Main background */
    .main .block-container {
        background: #111827;
        padding-top: 2rem;
        max-width: 1200px;
    }
    body, .stApp {
        background-color: #111827;
        color: #e0e6f0;
    }

    /* Cards */
    .card {
        background: #1a2235;
        border: 1px solid #243050;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Section headers */
    h1, h2, h3 {
        color: #e0e6f0 !important;
    }

    /* Accent buttons */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.2rem;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton > button:hover {
        opacity: 0.85;
    }

    /* Danger buttons */
    .danger-btn > button {
        background: linear-gradient(135deg, #ef4444, #dc2626) !important;
    }

    /* Inputs */
    .stTextInput input, .stTextArea textarea, .stSelectbox div {
        background: #1e293b !important;
        color: #e0e6f0 !important;
        border-color: #334155 !important;
        border-radius: 8px !important;
    }

    /* Sliders */
    .stSlider .stSlider-thumb { background: #3b82f6; }

    /* Success / error messages */
    .stSuccess { background: #052e16; border-left: 4px solid #22c55e; }
    .stError   { background: #450a0a; border-left: 4px solid #ef4444; }
    .stInfo    { background: #0c1a2e; border-left: 4px solid #3b82f6; }
    .stWarning { background: #1c1003; border-left: 4px solid #f59e0b; }

    /* Dataframes */
    .stDataFrame { border-radius: 8px; overflow: hidden; }

    /* Tag badges */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #1e3a5f;
        color: #60a5fa;
        margin-right: 4px;
    }

    /* Nav item active */
    .nav-active {
        background: #1e3a5f;
        border-radius: 8px;
        padding: 0.4rem 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## DocSense")
    st.markdown("**Admin Console**")
    st.divider()
    page = st.radio(
        "Navigation",
        ["Document Ingestion", "Vector DB Viewer", "Vector DB Manager"],
        label_visibility="collapsed",
    )
    st.divider()

    # Index status
    if vs.index_exists():
        chunks = vs.get_all_chunks()
        sources = vs.get_unique_sources()
        st.markdown(f"**Index Status**")
        st.markdown(f"- Chunks: `{len(chunks)}`")
        st.markdown(f"- Documents: `{len(sources)}`")
    else:
        st.warning("No index found. Index documents first.")


# ── Page: Document Ingestion ─────────────────────────────────────────────────
if page == "Document Ingestion":
    st.markdown("## Document Ingestion")
    st.markdown(
        "Point to a folder or upload files. Configure chunking, then build or update the index."
    )

    tab_folder, tab_upload = st.tabs(["Folder Path", "File Upload"])

    file_paths = []

    with tab_folder:
        col1, col2 = st.columns([3, 1])
        with col1:
            folder = st.text_input(
                "Folder path",
                placeholder=r"C:\Documents\MyKnowledgeBase",
                help="All supported files in this folder will be indexed.",
            )
        with col2:
            recursive = st.checkbox("Include sub-folders", value=True)

        if folder:
            if Path(folder).is_dir():
                found = collect_files_from_folder(folder, recursive=recursive)
                if found:
                    st.success(f"Found {len(found)} supported file(s).")
                    with st.expander("Preview files"):
                        for f in found:
                            st.markdown(f"- `{f}`")
                    file_paths = found
                else:
                    st.warning(
                        f"No supported files found. Supported: {', '.join(supported_extensions())}"
                    )
            else:
                st.error("Folder not found. Please check the path.")

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload documents",
            type=[e.lstrip(".") for e in supported_extensions()],
            accept_multiple_files=True,
        )
        if uploaded:
            # Save to a temp area in the project
            upload_dir = Path("uploads")
            upload_dir.mkdir(exist_ok=True)
            saved = []
            for uf in uploaded:
                dest = upload_dir / uf.name
                dest.write_bytes(uf.read())
                saved.append(str(dest))
            st.success(f"{len(saved)} file(s) ready.")
            file_paths = saved

    st.divider()

    # Chunking settings
    st.markdown("### Chunking Settings")
    col_s, col_cs, col_ov = st.columns(3)
    with col_s:
        strategy = st.selectbox(
            "Strategy",
            options=list(STRATEGY_LABELS.keys()),
            format_func=lambda k: STRATEGY_LABELS[k],
        )
    with col_cs:
        chunk_size = st.slider("Chunk size (chars)", 200, 4000, 1000, 50)
    with col_ov:
        chunk_overlap = st.slider("Overlap (chars)", 0, 500, 200, 10)

    overwrite = st.checkbox(
        "Overwrite existing index",
        value=False,
        help="If unchecked, new documents are added to the existing index.",
    )

    st.divider()

    col_btn, col_status = st.columns([1, 3])
    with col_btn:
        index_clicked = st.button("Index Documents", use_container_width=True)

    if index_clicked:
        if not file_paths:
            st.error("Please select a folder or upload files first.")
        else:
            progress = st.progress(0, "Loading documents...")
            try:
                docs = load_documents(file_paths)
                progress.progress(33, f"Loaded {len(docs)} document sections. Chunking...")

                chunks = chunk_documents(docs, strategy, chunk_size, chunk_overlap)
                progress.progress(66, f"Created {len(chunks)} chunks. Embedding & indexing...")

                if overwrite or not vs.index_exists():
                    vs.build_index(chunks)
                else:
                    vs.add_chunks(chunks)

                progress.progress(100, "Done!")
                st.success(
                    f"Indexed {len(chunks)} chunks from {len(file_paths)} file(s)."
                )
                st.rerun()

            except Exception as exc:
                progress.empty()
                st.error(f"Indexing failed: {exc}")


# ── Page: Vector DB Viewer ───────────────────────────────────────────────────
elif page == "Vector DB Viewer":
    st.markdown("## Vector DB Viewer")

    if not vs.index_exists():
        st.info("No index found. Go to Document Ingestion to build one.")
    else:
        chunks = vs.get_all_chunks()
        sources = vs.get_unique_sources()

        st.markdown(f"**{len(chunks)} chunks** across **{len(sources)} document(s)**")

        # Filter by source
        filter_source = st.selectbox(
            "Filter by document",
            ["All"] + sources,
            key="viewer_filter",
        )

        if filter_source != "All":
            visible = [c for c in chunks if c.metadata.get("source") == filter_source]
        else:
            visible = chunks

        # Search within chunks
        search_q = st.text_input("Search chunk text", placeholder="keyword...")
        if search_q:
            visible = [c for c in visible if search_q.lower() in c.page_content.lower()]

        st.markdown(f"Showing **{len(visible)}** chunk(s)")

        # Build a display dataframe
        rows = []
        for doc in visible:
            m = doc.metadata
            rows.append(
                {
                    "ID": m.get("doc_id", "—")[:8] + "…",
                    "Source": Path(m.get("source", "unknown")).name,
                    "Chunk #": m.get("chunk_index", "—"),
                    "Page": m.get("page", "—"),
                    "Strategy": m.get("strategy_used", "—"),
                    "Size": m.get("chunk_size_used", "—"),
                    "Preview": doc.page_content[:120].replace("\n", " ") + "…",
                }
            )

        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No chunks match the current filter.")

        # Full chunk view
        if visible:
            st.divider()
            st.markdown("### Full Chunk Inspector")
            chunk_labels = [
                f"[{c.metadata.get('chunk_index','?')}] {Path(c.metadata.get('source','?')).name}"
                for c in visible
            ]
            selected_idx = st.selectbox("Select chunk", range(len(visible)), format_func=lambda i: chunk_labels[i])
            sel_chunk = visible[selected_idx]
            st.markdown(f"**Source:** `{sel_chunk.metadata.get('source', '—')}`")
            st.markdown(f"**Metadata:** `{sel_chunk.metadata}`")
            st.text_area("Content", sel_chunk.page_content, height=250, disabled=True)


# ── Page: Vector DB Manager ──────────────────────────────────────────────────
elif page == "Vector DB Manager":
    st.markdown("## Vector DB Manager")

    if not vs.index_exists():
        st.info("No index found. Go to Document Ingestion to build one.")
    else:
        chunks = vs.get_all_chunks()
        sources = vs.get_unique_sources()

        # ── Delete entire document ──
        st.markdown("### Remove a Document")
        col_del, col_btn_del = st.columns([3, 1])
        with col_del:
            doc_to_delete = st.selectbox("Select document to remove", sources, key="delete_doc")
        with col_btn_del:
            st.markdown("<br>", unsafe_allow_html=True)
            with st.container():
                if st.button("Delete Document", key="btn_del_doc"):
                    count = vs.delete_by_source(doc_to_delete)
                    if count:
                        st.success(f"Deleted {count} chunk(s) from '{Path(doc_to_delete).name}'.")
                        st.rerun()
                    else:
                        st.warning("No chunks found for that document.")

        st.divider()

        # ── Edit a chunk ──
        st.markdown("### Edit a Chunk")

        filter_src = st.selectbox("Filter by document", ["All"] + sources, key="mgr_filter")
        if filter_src != "All":
            editable = [c for c in chunks if c.metadata.get("source") == filter_src]
        else:
            editable = chunks

        if editable:
            chunk_labels = [
                f"[{c.metadata.get('chunk_index','?')}] {Path(c.metadata.get('source','?')).name}"
                for c in editable
            ]
            edit_idx = st.selectbox("Select chunk to edit", range(len(editable)), format_func=lambda i: chunk_labels[i])
            edit_chunk = editable[edit_idx]
            edit_doc_id = edit_chunk.metadata.get("doc_id", "")

            new_text = st.text_area(
                "Edit chunk content",
                value=edit_chunk.page_content,
                height=200,
                key="edit_area",
            )

            col_save, col_del_chunk = st.columns(2)
            with col_save:
                if st.button("Save Changes", key="save_chunk"):
                    if new_text.strip() == "":
                        st.error("Content cannot be empty.")
                    elif edit_doc_id:
                        ok = vs.update_chunk(edit_doc_id, new_text)
                        if ok:
                            st.success("Chunk updated and re-embedded.")
                            st.rerun()
                        else:
                            st.error("Update failed — chunk ID not found in index.")
                    else:
                        st.error("This chunk has no doc_id. Try re-indexing the document.")

            with col_del_chunk:
                if st.button("Delete This Chunk", key="del_single_chunk"):
                    if edit_doc_id:
                        ok = vs.delete_chunk_by_id(edit_doc_id)
                        if ok:
                            st.success("Chunk deleted.")
                            st.rerun()
                        else:
                            st.error("Delete failed — chunk not found.")
                    else:
                        st.error("No doc_id on this chunk.")
        else:
            st.info("No chunks available.")

        st.divider()

        # ── Danger zone ──
        st.markdown("### Danger Zone")
        with st.expander("Clear entire index", expanded=False):
            st.warning(
                "This will permanently delete all chunks and the FAISS index. "
                "You will need to re-index all documents."
            )
            confirm = st.text_input("Type DELETE to confirm", key="danger_confirm")
            if st.button("Clear Index", key="clear_index_btn"):
                if confirm == "DELETE":
                    import shutil
                    idx_path = vs._INDEX_DIR
                    for f in idx_path.glob("*"):
                        f.unlink()
                    st.success("Index cleared. You can now re-index documents.")
                    st.rerun()
                else:
                    st.error("Please type DELETE to confirm.")
