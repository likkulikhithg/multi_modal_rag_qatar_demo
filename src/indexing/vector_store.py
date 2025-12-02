# src/indexing/vector_store.py


import os
import pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors

def save_faiss_index(embeddings, out_path: str):
    """
    Create a NearestNeighbors index from embeddings and save it to disk.
    embeddings: numpy array of shape (N, D) or list
    out_path: path to write the index file (will be a pickle file)
    """
    if isinstance(embeddings, list):
        embeddings = np.array(embeddings, dtype="float32")
    else:
        embeddings = np.asarray(embeddings, dtype="float32")

    if embeddings.ndim != 2:
        raise ValueError("embeddings must be 2D array (N, D)")

    # Build a NearestNeighbors index (brute force, L2)
    nn = NearestNeighbors(n_neighbors=10, algorithm="brute", metric="euclidean")
    nn.fit(embeddings)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Save both the fitted NN model and the embeddings shape/dtype for compatibility
    payload = {
        "nn_model": nn,
        "embeddings_shape": embeddings.shape,
        "dtype": str(embeddings.dtype)
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved NearestNeighbors index to: {out_path}")


def load_index(path: str):
    """Load the saved index (returns payload)."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload


def search_index(path: str, query_vec: np.ndarray, top_k: int = 5):
    """
    Search the saved index file for nearest neighbors.
    query_vec: numpy array of shape (D,) or (1,D)
    Returns: distances, indices
    """
    payload = load_index(path)
    nn = payload["nn_model"]
    q = np.asarray(query_vec, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    distances, indices = nn.kneighbors(q, n_neighbors=top_k)
    return distances[0].tolist(), indices[0].tolist()
