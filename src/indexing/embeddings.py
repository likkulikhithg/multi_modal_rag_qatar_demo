# src/indexing/embeddings.py

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model once (will download if missing)
_MODEL_NAME = "all-MiniLM-L6-v2"
_embedding_model = SentenceTransformer(_MODEL_NAME)


def embed_chunk_text(text: str) -> np.ndarray:
    """
    Embed a single text string and return a 1D numpy array.
    """
    vec = _embedding_model.encode(text, convert_to_numpy=True)
    return np.asarray(vec, dtype="float32")


def embed_chunks(chunks: List[object]) -> np.ndarray:
    """
    Accepts a list of DocumentChunk-like objects (anything with a .content attribute or strings).
    Returns a 2D numpy array of shape (N, D).
    """
    texts = []
    for c in chunks:
        # chunk may be a plain string or an object with .content
        if isinstance(c, str):
            texts.append(c)
        else:
            # safe attribute access
            texts.append(getattr(c, "content", str(c)))

    embeddings = _embedding_model.encode(texts, convert_to_numpy=True)
    return np.asarray(embeddings, dtype="float32")


def embed_query(query: str) -> np.ndarray:
    """
    Embed a user query and return a 2D numpy array ready for FAISS search.
    """
    vec = _embedding_model.encode([query], convert_to_numpy=True)
    return np.asarray(vec, dtype="float32")
