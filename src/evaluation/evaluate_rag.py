# src/evaluation/evaluate_rag.py
import os
import sys
import json
import pickle
import numpy as np

# Make src importable when running as a script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.append(PROJECT_ROOT)

from indexing.embeddings import embed_query
from indexing.vector_store import load_index, search_index, load_index as _li  # for clarity
from generation.qa_pipeline import build_prompt, generate_answer

# Paths
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
INDEX_PATH = os.path.join(BASE_DIR, "data", "processed", "qatar_index.faiss")
META_PATH = os.path.join(BASE_DIR, "data", "processed", "qatar_metadata.pkl")
EVAL_JSON = os.path.join(CURRENT_DIR, "eval_questions_qatar.json")


def load_metadata(meta_path: str):
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    # meta is expected to be a list of DocumentChunk-like objects
    return meta


def display_hit_info(indices, distances, metadata):
    hits = []
    for idx, dist in zip(indices, distances):
        if idx < 0 or idx >= len(metadata):
            continue
        m = metadata[idx]
        # handle both dataclass objects and dicts
        page = getattr(m, "page", m.get("page") if isinstance(m, dict) else None)
        modality = getattr(m, "modality", m.get("modality") if isinstance(m, dict) else None)
        content = getattr(m, "content", m.get("content") if isinstance(m, dict) else str(m))
        hits.append({"index": idx, "score": float(dist), "page": page, "modality": modality, "content": content})
    return hits


def main():
    # sanity checks
    if not os.path.exists(INDEX_PATH):
        print(f"Index not found at {INDEX_PATH}. Run build_index.py first.")
        return
    if not os.path.exists(META_PATH):
        print(f"Metadata not found at {META_PATH}. Run build_index.py first.")
        return
    if not os.path.exists(EVAL_JSON):
        print(f"Evaluation file not found at {EVAL_JSON}.")
        return

    metadata = load_metadata(META_PATH)

    # load evaluation questions
    with open(EVAL_JSON, "r", encoding="utf-8") as f:
        eval_questions = json.load(f)

    print(f"Loaded {len(eval_questions)} evaluation questions.")
    print("Using index:", INDEX_PATH)
    print("Using metadata:", META_PATH)
    print("-" * 80)

    for item in eval_questions:
        qid = item.get("id", "")
        qtext = item.get("question", item.get("query", ""))
        print(f"\nQ [{qid}]: {qtext}\n")

        # embed query
        q_vec = embed_query(qtext)  # shape (1, D) or (D,)
        # search the saved index file
        try:
            distances, indices = search_index(INDEX_PATH, q_vec, top_k=6)
        except Exception as e:
            print("Error while searching index:", e)
            continue

        # show retrieved hits
        hits = display_hit_info(indices, distances, metadata)
        print("Top retrieved contexts:")
        for i, h in enumerate(hits):
            print(f" {i+1}. page={h['page']} modality={h['modality']} score={h['score']:.4f}")
            snippet = h["content"].strip().replace("\n", " ")
            print("    ", snippet[:360].strip(), "...\n")

        # build prompt using top 4 contexts
        top_contexts = hits[:4]
        contexts_for_prompt = []
        for h in top_contexts:
            contexts_for_prompt.append({
                "page": h["page"],
                "modality": h["modality"],
                "content": h["content"]
            })

        prompt = build_prompt(qtext, contexts_for_prompt)
        answer = generate_answer(prompt)

        # Build a clean Sources line from the top_contexts we passed into the prompt
        pages_used = [c.get("page") for c in contexts_for_prompt if c.get("page") is not None]
        pages_used = sorted(set(pages_used))
        sources_line = "Sources: " + ", ".join(f"p{p}" for p in pages_used) if pages_used else "Sources: unknown"

        print("MODEL ANSWER:\n", answer.strip())
        # If generate_answer already included a Sources line, we still print ours afterward for clarity
        print(sources_line)
        print("-" * 80)



if __name__ == "__main__":
    main()
