import pytest
from src.chunking import HealthcareChunker

def test_recursive_chunking_character_limits():
    text = "Urban healthcare systems require resilient primary infrastructure. " * 30
    chunker = HealthcareChunker(chunk_size=300, chunk_overlap=50, method="recursive")
    pages = [{
        "text": text,
        "page_number": 1,
        "filename": "test_doc.pdf",
        "title": "Test Doc",
        "organization": "WHO",
        "domain": "Urban Health",
        "url": "http://example.com"
    }]
    chunks = chunker.split_pages(pages)
    assert len(chunks) > 1
    for c in chunks:
        assert c["char_count"] <= 350
        assert "filename" in c
        assert c["page_number"] == 1

def test_fixed_chunking():
    text = "A" * 1000
    chunker = HealthcareChunker(chunk_size=400, chunk_overlap=100, method="fixed")
    pages = [{
        "text": text,
        "page_number": 2,
        "filename": "fixed_doc.pdf",
        "title": "Fixed Doc",
        "organization": "MoHFW",
        "domain": "Testing",
        "url": "http://example.com"
    }]
    chunks = chunker.split_pages(pages)
    assert len(chunks) >= 3
    assert chunks[0]["char_count"] == 400
