# ocr_images.py

def ocr_pdf(pdf_path: str, doc_id: str):
    """
    OCR disabled — pdf2image / Tesseract not installed.
    Returning empty list to continue pipeline.
    """
    print(" OCR skipped (pdf2image / tesseract not installed).")
    return []
