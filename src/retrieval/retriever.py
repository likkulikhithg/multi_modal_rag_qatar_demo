from sentence_transformers import SentenceTransformer
import numpy as np

query_model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve(query: str, vector_store, top_k=5):
    q_vec = query_model.encode(query)
    return vector_store.search(q_vec, top_k=top_k)
