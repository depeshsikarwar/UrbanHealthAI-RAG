import os
import json
import re
from typing import List, Dict, Any
import pymupdf  # PyMuPDF
from config import DOCUMENTS_DIR, SOURCES_FILE

def clean_text(text: str) -> str:
    """Cleans extracted PDF text while preserving sentence boundaries and paragraphs."""
    if not text:
        return ""
    # Remove null bytes and non-printable chars
    text = text.replace("\x00", " ")
    # Replace weird hyphenation across lines
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    # Replace consecutive multiple spaces with single space
    text = re.sub(r'[ \t]+', ' ', text)
    # Normalize multiple newlines to double newline
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    return text.strip()

def load_sources_metadata() -> Dict[str, Dict[str, Any]]:
    """Loads sources metadata mapping by filename."""
    if not os.path.exists(SOURCES_FILE):
        return {}
    with open(SOURCES_FILE, "r") as f:
        sources = json.load(f)
    return {s["filename"]: s for s in sources}

def extract_pdf_pages(pdf_path: str, metadata_override: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """
    Extracts text page-by-page from a PDF using PyMuPDF.
    Preserves document name, page number, and source metadata.
    """
    filename = os.path.basename(pdf_path)
    sources_meta = load_sources_metadata()
    meta = metadata_override or sources_meta.get(filename, {
        "title": filename,
        "organization": "Uploaded Document",
        "domain": "General Urban Health",
        "url": "Local / User Uploaded",
        "verified": False,
        "status": "Unverified Document"
    })

    pages_data = []
    try:
        doc = pymupdf.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            raw_text = page.get_text("text")
            cleaned = clean_text(raw_text)
            if cleaned and len(cleaned) > 40:
                pages_data.append({
                    "text": cleaned,
                    "page_number": page_num + 1,
                    "filename": filename,
                    "title": meta.get("title", filename),
                    "organization": meta.get("organization", "Official Organization"),
                    "domain": meta.get("domain", "Urban Health"),
                    "url": meta.get("url", ""),
                    "verified": meta.get("verified", True),
                    "status": meta.get("status", "Verified Official Source")
                })
        doc.close()
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")

    return pages_data

def load_all_documents(documents_dir: str = str(DOCUMENTS_DIR)) -> List[Dict[str, Any]]:
    """Loads all PDF documents from the documents directory."""
    all_pages = []
    if not os.path.exists(documents_dir):
        return []
        
    pdf_files = [f for f in os.listdir(documents_dir) if f.lower().endswith(".pdf")]
    for fname in sorted(pdf_files):
        fpath = os.path.join(documents_dir, fname)
        pages = extract_pdf_pages(fpath)
        all_pages.extend(pages)
        
    return all_pages
