# src/ingestion/parse_pdf.py
import uuid
from typing import List
from dataclasses import asdict

from indexing.chunking import DocumentChunk

# pdfminer imports
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer, LAParams


def extract_text_chunks(pdf_path: str, doc_id: str, min_chunk_length: int = 50) -> List[DocumentChunk]:
    """
    Extract text using pdfminer.six (pure python). It doesn't provide exact block bbox
    like PyMuPDF but is robust and quick on Windows without compiling.
    """
    chunks: List[DocumentChunk] = []
    laparams = LAParams()
    page_num = 0
    for page_layout in extract_pages(pdf_path, laparams=laparams):
        page_num += 1
        for element in page_layout:
            if isinstance(element, LTTextContainer):
                text = element.get_text().strip()
                if len(text) < min_chunk_length:
                    continue
                chunk = DocumentChunk(
                    id=str(uuid.uuid4()),
                    doc_id=doc_id,
                    page=page_num,
                    modality="text",
                    content=text,
                    extra=None
                )
                chunks.append(chunk)
    return chunks


if __name__ == "__main__":
    pdf = "../data/raw/qatar_test_doc.pdf"
    doc_id = "qatar_article_iv"
    result = extract_text_chunks(pdf, doc_id)
    print(f"Extracted {len(result)} text chunks.")
    if result:
        print("Sample chunk:\n", result[0].content[:500])
