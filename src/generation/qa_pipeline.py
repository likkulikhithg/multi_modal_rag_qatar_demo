# src/generation/qa_pipeline.py
import os
from typing import List, Dict
from dotenv import load_dotenv

# optional OpenAI use
try:
    import openai
except Exception:
    openai = None

load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if openai is not None and OPENAI_KEY:
    openai.api_key = OPENAI_KEY


def build_prompt(query: str, contexts: List[Dict]) -> str:
    """
    Build a prompt that includes retrieved context with page numbers
    and modalities, and instructs the model to ground its answer.
    `contexts` is a list of dicts with keys: page, modality, content
    """
    context_strs = []
    for c in contexts:
        snippet = c.get("content", "")[:800].replace("\n", " ")
        context_strs.append(f"[Page {c.get('page', '?')} | {c.get('modality', 'text')}]\n{snippet}")

    context_block = "\n\n---\n\n".join(context_strs)

    prompt = (
        "You are a helpful assistant answering questions strictly based on the provided document excerpts.\n\n"
        f"Question:\n{query}\n\n"
        "Context (excerpts with page numbers and modalities):\n"
        f"{context_block}\n\n"
        "Instructions:\n"
        "- Answer using ONLY the information in the context.\n"
        "- Be concise and factual.\n"
        '- If the answer cannot be found in the context, respond: "I cannot find this in the document."\n'
        '- At the end, list pages used in the format: "Sources: pX, pY".'
    )
    return prompt.strip()


def _extractive_fallback(prompt: str) -> str:
    """
    Simple fallback: extract the most relevant sentences from the prompt/context.
    This keeps evaluation runnable even if the OpenAI call is not configured.
    """
    # Heuristic: take the context block after "Context (excerpts"
    parts = prompt.split("Context (excerpts", 1)
    if len(parts) < 2:
        return "No context available to generate an answer."

    ctx = parts[1]
    # grab first 1500 chars of contexts as a 'summary' fallback
    excerpt = ctx[:1500].strip()
    # build a short reply that quotes the context and lists sources
    # try to extract pages mentioned
    pages = []
    for token in excerpt.split():
        if token.startswith("[Page"):
            # format like [Page 3 |
            try:
                p = token.replace("[Page", "").replace("[", "").replace("|", "").strip()
                # keep numeric part
                pnum = ''.join(ch for ch in p if ch.isdigit())
                if pnum:
                    pages.append(int(pnum))
            except Exception:
                continue
    pages = sorted(set(pages))
    sources = ", ".join(f"p{p}" for p in pages) if pages else "unknown"

    answer = "Based on the provided document excerpts:\n\n"
    answer += excerpt[:1000].strip()
    answer += f"\n\nSources: {sources}"
    return answer


def generate_answer(prompt: str) -> str:
    """
    Generate answer using OpenAI if available, otherwise fallback to extractive.
    Returns string.
    """
    # Use OpenAI if available and API key present
    if openai is not None and OPENAI_KEY:
        try:
            # Use ChatCompletion where available
            # We try `openai.ChatCompletion.create` for compatibility; if your openai lib differs adjust accordingly.
            if hasattr(openai, "ChatCompletion"):
                resp = openai.ChatCompletion.create(
                    model="gpt-4o-mini" if "gpt-4o-mini" in getattr(openai, "__dict__", {}) else "gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a precise assistant for document QA."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    max_tokens=512,
                )
                # ChatCompletion response parsing:
                if "choices" in resp and len(resp.choices) > 0:
                    # new style: resp.choices[0].message.content
                    try:
                        return resp.choices[0].message.content.strip()
                    except Exception:
                        return str(resp.choices[0].text).strip()
            # fallback to openai.Completion (older)
            if hasattr(openai, "Completion"):
                resp = openai.Completion.create(
                    model="text-davinci-003",
                    prompt=prompt,
                    temperature=0.2,
                    max_tokens=512,
                )
                return resp.choices[0].text.strip()
        except Exception as e:
            # don't crash — fallback to extractive
            return f"[OpenAI call failed: {e}]\n\n" + _extractive_fallback(prompt)

    # No API key or no openai module — use extractive fallback
    return _extractive_fallback(prompt)


if __name__ == "__main__":
    # quick smoke test when run directly
    sample_ctx = [{"page": 1, "modality": "text", "content": "Qatar's GDP is projected to grow by 3% in 2024."}]
    p = build_prompt("What is Qatar's GDP projection for 2024?", sample_ctx)
    print("PROMPT:\n", p[:1000])
    print("\nFALLBACK ANSWER:\n", generate_answer(p))
