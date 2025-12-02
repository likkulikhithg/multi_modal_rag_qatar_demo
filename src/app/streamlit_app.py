# streamlit_app.py
"""
Streamlit app for the Multi-Modal RAG demo.
This file is written to be runnable by `streamlit run` directly.
It adjusts sys.path so imports from src/* work even when the module
is executed as a top-level script by Streamlit.
"""

import os
import sys
from pathlib import Path

# Make project root importable (project_root /src is where our modules live)
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[2]  # multi_modal_rag/
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))  # ensure src/ is importable

import streamlit as st
import pickle
import numpy as np

# Imports from the project (now that src/ is on sys.path)
from indexing.embeddings import embed_query
from indexing.vector_store import load_index, search_index, load_index as _li  # if available
from generation.qa_pipeline import build_prompt, generate_answer

# UI settings
st.set_page_config(page_title="Multi-Modal RAG — Qatar Demo", layout="wide")

st.header("Multi-Modal RAG — Qatar PDF (Demo)")
st.write("Ask questions about the provided PDF. Retrieval is from a saved vector index.")

# Paths
DATA_DIR = PROJECT_ROOT / "data" / "processed"
INDEX_PATH = DATA_DIR / "qatar_index.faiss"
META_PATH = DATA_DIR / "qatar_metadata.pkl"

# Load metadata if available
@st.cache_data(show_spinner=False)
def load_metadata(meta_path: str):
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return meta

metadata = load_metadata(str(META_PATH))

if metadata is None:
    st.warning("Index / metadata not found. Run `build_index.py` first to generate the embeddings and index.")
    st.stop()

# Sidebar controls
with st.sidebar:
    st.write("### Settings")
    top_k = st.slider("Number of retrieved contexts (top k)", min_value=1, max_value=10, value=6)
    use_openai = st.checkbox("Use OpenAI API (if key set in .env)", value=False)
    st.markdown("---")
    st.write("Index file:")
    st.write(str(INDEX_PATH))

# Query input
query = st.text_input("Enter your question about the document", "")

if st.button("Retrieve & Answer") and query.strip():
    with st.spinner("Embedding and searching..."):
        try:
            q_vec = embed_query(query)  # shape (1,D)
        except Exception as e:
            st.error(f"Failed to embed query: {e}")
            raise

        try:
            distances, indices = search_index(str(INDEX_PATH), q_vec, top_k=top_k)
        except Exception as e:
            st.error(f"Search failed: {e}")
            raise

    # Build and show retrieved contexts
    hits = []
    for dist, idx in zip(distances, indices):
        if idx is None or idx < 0 or idx >= len(metadata):
            continue
        m = metadata[idx]
        page = getattr(m, "page", None) if not isinstance(m, dict) else m.get("page")
        modality = getattr(m, "modality", None) if not isinstance(m, dict) else m.get("modality")
        content = getattr(m, "content", str(m)) if not isinstance(m, dict) else m.get("content", str(m))
        hits.append({"index": idx, "score": float(dist), "page": page, "modality": modality, "content": content})

    st.subheader("Top retrieved contexts")
    for i, h in enumerate(hits):
        with st.expander(f"{i+1}. page={h['page']} modality={h['modality']} score={h['score']:.4f}", expanded=(i < 2)):
            st.write(h["content"][:2000].replace("\n", " "))

    # Build prompt from top contexts and generate answer
    top_contexts = [{"page": h["page"], "modality": h["modality"], "content": h["content"]} for h in hits[:4]]
    prompt = build_prompt(query, top_contexts)

    with st.spinner("Generating answer..."):
        try:
            answer = generate_answer(prompt)
        except Exception as e:
            answer = f"Answer generation failed: {e}\n\nFalling back to extractive summary."
            st.error(answer)
            answer = generate_answer(prompt)  # fallback inside function

    st.subheader("Answer")
    st.write(answer)

    # Show explicit Sources line computed from the contexts we used
    pages_used = [c.get("page") for c in top_contexts if c.get("page") is not None]
    pages_used = sorted(set(pages_used))
    sources_line = ", ".join(f"p{p}" for p in pages_used) if pages_used else "unknown"
    st.caption(f"Sources: {sources_line}")

    st.success("Done.")

st.markdown("---")
st.write("Project: multi_modal_rag — demo app. Use the sidebar to change retrieval settings.")
