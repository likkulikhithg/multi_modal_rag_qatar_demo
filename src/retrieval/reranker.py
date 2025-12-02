def rerank(query: str, hits: list):
    q = query.lower()

    for h in hits:
        boost = 0.0

        if h["modality"] == "table" and any(word in q for word in ["gdp", "table", "percent", "inflation"]):
            boost -= 0.15

        if h["modality"] == "image" and any(word in q for word in ["figure", "chart", "graph"]):
            boost -= 0.10

        h["final_score"] = h["score"] + boost

    return sorted(hits, key=lambda x: x["final_score"])
