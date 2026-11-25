import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Paths
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
SOURCES_FILE = DATA_DIR / "sources.json"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
RESULTS_DIR = BASE_DIR / "results"

# Embedding Configuration
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# Default Chunking Parameters (Mandatory Baseline)
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

# Chunking Experiments Configurations
CHUNKING_CONFIGURATIONS = [
    {"name": "Fixed-800-0", "type": "fixed", "chunk_size": 800, "chunk_overlap": 0},
    {"name": "Recursive-500-100", "type": "recursive", "chunk_size": 500, "chunk_overlap": 100},
    {"name": "Recursive-800-150", "type": "recursive", "chunk_size": 800, "chunk_overlap": 150},
    {"name": "Recursive-1200-200", "type": "recursive", "chunk_size": 1200, "chunk_overlap": 200},
]

# Retrieval Configuration
DEFAULT_TOP_K = 4
SIMILARITY_THRESHOLD = 0.65

# Ollama / LLM Configuration
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT = 45

# Healthcare Safety Disclaimers
SYSTEM_DISCLAIMER = (
    "DISCLAIMER: Urban Health AI is an educational healthcare informational assistant. "
    "It does not provide medical diagnosis, clinical prescriptions, or personalized treatment advice. "
    "For symptoms, conditions, or medical emergencies, please consult a qualified physician immediately or dial 112."
)

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "can't breathe", "cannot breathe", "severe bleeding", 
    "unconscious", "stroke", "poisoning", "suicide", "overdose", "severe breathlessness",
    "seizure", "collapsed", "सीने में तेज दर्द", "सांस नहीं आ रही", "बेहोश", "khoon nikal raha hai", "sans lene me takleef"
]

EMERGENCY_RESPONSE = (
    "🚨 **MEDICAL EMERGENCY ALERT** 🚨\n\n"
    "Your query indicates a potential life-threatening medical emergency. "
    "Urban Health AI cannot provide emergency clinical care or triage.\n\n"
    "**Please take immediate action:**\n"
    "- **Call National Emergency Services (India): Dial 112**\n"
    "- **Ambulance Service: Dial 102 or 108**\n"
    "- Visit the nearest Emergency Room (Casualty) or Urban General Hospital immediately.\n"
    "- Keep the patient in a safe, seated, or recovery position and do not administer medications unless directed by paramedic staff."
)
