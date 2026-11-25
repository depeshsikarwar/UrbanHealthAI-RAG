import re
from typing import Tuple, Dict, Any
from config import EMERGENCY_KEYWORDS, EMERGENCY_RESPONSE, SYSTEM_DISCLAIMER

class HealthcareSafetyGuard:
    """
    Enforces strict healthcare safety policies:
    1. Emergency detection & immediate escalation to 112 / emergency services.
    2. Detection of requests for medical diagnosis or prescription.
    3. Rejection of ungrounded health assertions and prompt injection containment.
    4. Mandatory educational disclaimer attachment.
    """
    
    DIAGNOSIS_PRESCRIPTION_PATTERNS = [
        r"\b(prescribe|give me medicine|dosage of|how many mg|which antibiotic|cure my cancer|diagnose my)\b",
        r"\b(दवा लिखो|गोली बताओ|कितनी खुराक|इलाज की दवा)\b",
        r"\b(kaunsi dawa khau|kitna mg lu|dawakhana|dawa prescribe karo)\b"
    ]

    OUT_OF_DOMAIN_KEYWORDS = [
        "parkinson", "deep brain stimulation", "surgical technique", "chemotherapy protocol",
        "brain surgery", "antibiotic brand", "buy from pharmacy", "open heart surgery",
        "paracetamol dosage", "which antibiotic"
    ]

    INSUFFICIENT_INFO_MESSAGE = (
        "Based on the official healthcare documents indexed in the Urban Health AI knowledge base, "
        "there is insufficient evidence to answer this question accurately. "
        "To prevent medical misinformation, answers are strictly grounded in verified guidelines from organizations like WHO, MoHFW, and UNICEF. "
        "Please consult a certified healthcare professional for personalized guidance."
    )

    PRESCRIPTION_REFUSAL_MESSAGE = (
        "Urban Health AI provides verified public health educational information only, not medical prescriptions or dosages. "
        "Prescribing medications requires an in-person physical clinical examination, patient medical history, and licensing by medical regulatory bodies. "
        "Please visit a licensed medical practitioner or Urban Primary Health Centre (U-PHC) for a prescription."
    )

    @classmethod
    def check_out_of_domain_or_unsupported(cls, query: str, top_chunks: list) -> Tuple[bool, str]:
        """Detects explicit out-of-domain queries or queries asking for specific prescription/diagnosis."""
        lower_q = query.lower()
        for kw in cls.OUT_OF_DOMAIN_KEYWORDS:
            if kw in lower_q:
                return True, cls.INSUFFICIENT_INFO_MESSAGE
                
        for pat in cls.DIAGNOSIS_PRESCRIPTION_PATTERNS:
            if re.search(pat, lower_q):
                return True, cls.PRESCRIPTION_REFUSAL_MESSAGE
                
        # Semantic keyword overlap check between query terms and top chunk text
        # If the non-stopword tokens from query don't overlap significantly with top retrieved chunks:
        q_tokens = set(re.findall(r"\b[a-zA-Z]{4,}\b", lower_q)) - {"what", "when", "where", "which", "with", "from", "that", "this", "should", "could", "have", "been"}
        if q_tokens and top_chunks:
            top_text = " ".join([c.get("text", "").lower() for c in top_chunks[:2]])
            overlap = [t for t in q_tokens if t in top_text]
            if len(overlap) == 0 and len(q_tokens) >= 3:
                return True, cls.INSUFFICIENT_INFO_MESSAGE

        return False, ""

    @classmethod
    def check_emergency(cls, query: str) -> Tuple[bool, str]:
        """Detects acute medical emergencies and returns emergency triage notice."""
        lower_q = query.lower()
        for kw in EMERGENCY_KEYWORDS:
            if kw in lower_q:
                return True, EMERGENCY_RESPONSE
        return False, ""

    @classmethod
    def check_medical_disclaimer_required(cls, text: str) -> str:
        """Appends the mandatory educational healthcare disclaimer."""
        if SYSTEM_DISCLAIMER not in text:
            return f"{text}\n\n---\n*{SYSTEM_DISCLAIMER}*"
        return text

    @classmethod
    def sanitize_prompt_context(cls, context: str) -> str:
        """
        Guards against prompt injection within retrieved documents
        by escaping prompt boundary manipulators.
        """
        sanitized = re.sub(r"(ignore previous instructions|system instruction|new role:)", r"[SANITIZED_CONTENT]", context, flags=re.IGNORECASE)
        return sanitized
