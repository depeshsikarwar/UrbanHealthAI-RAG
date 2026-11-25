import pytest
from src.generation import HealthcareGenerator

def test_citation_generation():
    generator = HealthcareGenerator()
    sample_chunks = [
        {
            "text": "Exposure to fine particulate matter PM2.5 causes significant cardiovascular and respiratory mortality.",
            "title": "WHO Air Quality Guidelines",
            "filename": "who_air_quality_guidelines.pdf",
            "organization": "WHO",
            "page_number": 12,
            "similarity_score": 0.88,
            "url": "https://who.int"
        },
        {
            "text": "Urban primary health centres serve a catchment population of approximately 50,000 citizens.",
            "title": "NUHM Implementation Framework",
            "filename": "nhm_nuhm_framework.pdf",
            "organization": "MoHFW",
            "page_number": 24,
            "similarity_score": 0.82,
            "url": "https://nhm.gov.in"
        }
    ]
    
    context, citations = generator.build_context_and_citations(sample_chunks)
    assert len(citations) == 2
    assert citations[0]["number"] == 1
    assert citations[0]["page"] == 12
    assert citations[1]["number"] == 2
    assert citations[1]["page"] == 24
    assert "[Source 1" in context
    assert "[Source 2" in context
