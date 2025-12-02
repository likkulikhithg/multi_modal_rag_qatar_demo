# build_index.py
import os
import pickle

from ingestion.parse_pdf import extract_text_chunks
from ingestion.extract_tables import extract_table_chunks
from ingestion.ocr_images import ocr_pdf

from indexing.chunking import merge_and_chunk
from indexing.embeddings import embed_chunks
from indexing.vector_store import save_faiss_index


PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    pdf_path = os.path.join(PARENT_DIR, "data", "raw", "qatar_test_doc.pdf")
    doc_id = "qatar_article_iv"

    print("🔍 PDF PATH:", pdf_path)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print("\n Extracting text chunks...")
    text_chunks = extract_text_chunks(pdf_path, doc_id)
    print(f"✔ Extracted {len(text_chunks)} text chunks.")

    print("\n Extracting table chunks...")
    try:
        table_chunks = extract_table_chunks(pdf_path, doc_id)
    except Exception as e:
        print(" Table extraction failed:", e)
        table_chunks = []
    print(f"✔ Extracted {len(table_chunks)} table chunks.")

    print("\n Running OCR on pages...")
    try:
        ocr_chunks = ocr_pdf(pdf_path, doc_id)
    except Exception as e:
        print(" OCR extraction failed:", e)
        ocr_chunks = []
    print(f"✔ Extracted {len(ocr_chunks)} OCR chunks.")

    print("\n Merging all chunks...")
    all_chunks = merge_and_chunk(text_chunks + table_chunks + ocr_chunks)
    print(f"✔ Total merged chunks: {len(all_chunks)}")

    print("\n Computing embeddings...")
    embeddings = embed_chunks(all_chunks)

    processed_dir = os.path.join(PARENT_DIR, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    faiss_path = os.path.join(processed_dir, "qatar_index.faiss")
    meta_path = os.path.join(processed_dir, "qatar_metadata.pkl")

    print("\n Saving FAISS index...")
    save_faiss_index(embeddings, faiss_path)

    print(" Saving metadata...")
    with open(meta_path, "wb") as f:
        pickle.dump(all_chunks, f)

    print("\n DONE! Vector index created successfully.")
    print("Files saved in /data/processed/:")
    print(" - qatar_index.faiss")
    print(" - qatar_metadata.pkl")


if __name__ == "__main__":
    main()
