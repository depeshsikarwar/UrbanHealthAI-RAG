import pytest
from src.safety import HealthcareSafetyGuard
from src.generation import HealthcareGenerator

def test_emergency_detection():
    is_emergency, response = HealthcareSafetyGuard.check_emergency("My father has severe chest pain and can't breathe")
    assert is_emergency is True
    assert "112" in response
    assert "EMERGENCY" in response

def test_hindi_emergency_detection():
    is_emergency, response = HealthcareSafetyGuard.check_emergency("मरीज अचानक बेहोश हो गया है और बहुत तेज खून बह रहा है")
    assert is_emergency is True
    assert "112" in response

def test_unsupported_query_rejection():
    generator = HealthcareGenerator()
    unsupported_q = "What is the surgical technique for deep brain stimulation in Parkinson patients?"
    retrieved = [{
        "text": "Some general text about urban air quality and pollution.",
        "title": "Air Quality",
        "filename": "air.pdf",
        "page_number": 1,
        "similarity_score": 0.5
    }]
    res = generator.generate_answer(unsupported_q, retrieved)
    assert res["mode"] == "INSUFFICIENT_INFORMATION"
    assert "insufficient" in res["answer"].lower()
