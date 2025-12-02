# src/indexing/chunking.py
from dataclasses import dataclass
from typing import Literal, Dict, Any, Optional, List
import hashlib

Modality = Literal["text", "table", "image"]


@dataclass
class DocumentChunk:
    """
    Unified representation for any piece of content
    extracted from the document (text, tables, OCR).
    """
    id: str
    doc_id: str
    page: int
    modality: Modality
    content: str
    extra: Optional[Dict[str, Any]] = None


def _fingerprint(text: str) -> str:
    """Stable short fingerprint for deduping."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def merge_and_chunk(chunks: List[DocumentChunk], min_len: int = 200, max_len: int = 1500) -> List[DocumentChunk]:
    """
    Simple merging + deduplication strategy:
    - Group chunks by (doc_id, page, modality)
    - Concatenate neighboring short text chunks until they reach min_len or max_len
    - Drop duplicates by fingerprint
    Returns a new list of DocumentChunk objects ready for embedding.
    """
    merged: List[DocumentChunk] = []
    seen = set()

    # Sort input to preserve document order
    chunks_sorted = sorted(chunks, key=lambda c: (c.doc_id, c.page, c.modality))

    buffer = None  # current accumulating chunk

    def flush_buffer():
        nonlocal buffer
        if buffer is None:
            return
        fp = _fingerprint(buffer.content)
        if fp not in seen and buffer.content.strip():
            seen.add(fp)
            merged.append(buffer)
        buffer = None

    for c in chunks_sorted:
        text = c.content.strip()
        if not text:
            continue

        # If buffer is empty, start new buffer
        if buffer is None:
            buffer = DocumentChunk(
                id=c.id,
                doc_id=c.doc_id,
                page=c.page,
                modality=c.modality,
                content=text,
                extra=c.extra,
            )
            # If it's already long enough, flush immediately
            if len(buffer.content) >= min_len:
                flush_buffer()
            continue

        # If same page/doc/modality, try to merge
        if c.doc_id == buffer.doc_id and c.page == buffer.page and c.modality == buffer.modality:
            # Append with a separator
            combined = buffer.content + "\n\n" + text
            # If combined is too long, flush existing buffer and start new one
            if len(combined) > max_len:
                flush_buffer()
                buffer = DocumentChunk(
                    id=c.id,
                    doc_id=c.doc_id,
                    page=c.page,
                    modality=c.modality,
                    content=text,
                    extra=c.extra,
                )
                # If single piece itself is too long, still flush it (keep as one chunk)
                if len(buffer.content) >= min_len:
                    flush_buffer()
            else:
                buffer.content = combined
                # flush if we have reached min_len
                if len(buffer.content) >= min_len:
                    flush_buffer()
        else:
            # Different doc/page/modality — flush current and start new
            flush_buffer()
            buffer = DocumentChunk(
                id=c.id,
                doc_id=c.doc_id,
                page=c.page,
                modality=c.modality,
                content=text,
                extra=c.extra,
            )
            if len(buffer.content) >= min_len:
                flush_buffer()

    # final flush
    flush_buffer()
    return merged
