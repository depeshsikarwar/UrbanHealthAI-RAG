# Urban Health AI — Urban Healthcare RAG Assistant

> **Bridging the Urban Healthcare Knowledge Gap.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-v0.2+-emerald.svg)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-green.svg)](https://github.com/facebookresearch/faiss)
[![License: Academic](https://img.shields.io/badge/License-University%20Assignment-lightgrey.svg)]()

Urban Health AI is a complete, functional, locally runnable Retrieval-Augmented Generation (RAG) assistant designed for university academic demonstration. It bridges the critical urban healthcare knowledge gap by retrieving verified guidance from genuine public health documents (WHO, MoHFW, NHM, UNICEF) and generating evidence-grounded answers with verifiable source citations.

---

## 📑 Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Key Features](#2-key-features)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Installation & Setup](#5-installation--setup)
6. [Ollama & Model Setup](#6-ollama--model-setup)
7. [Document Ingestion](#7-document-ingestion)
8. [Running the Application](#8-running-the-application)
9. [Running Evaluations & Benchmarks](#9-running-evaluations--benchmarks)
10. [Running Automated Tests](#10-running-automated-tests)
11. [Project Structure](#11-project-structure)
12. [Academic Deliverables](#12-academic-deliverables)
13. [Limitations](#13-limitations)

---

## 1. Problem Statement
Urban populations face unique and intensifying healthcare challenges:
- High ambient air pollution (PM2.5, PM10) causing chronic obstructive pulmonary disease (COPD), pediatric asthma, and cardiovascular stress.
- Severe water contamination and inadequate sanitation causing recurrent waterborne outbreaks (cholera, viral hepatitis, diarrhoeal illnesses).
- Vector-borne epidemics (Dengue, Malaria, Chikungunya) due to dense concrete settlements and unmanaged open water storage.
- Dense urban poverty with unequal access to trustworthy public health infrastructure.

Moreover, online medical misinformation leads citizens to self-medicate or miss early warning signs. **Urban Health AI** provides an AI-powered educational assistant strictly grounded in official healthcare guidelines, eliminating hallucinations and attaching page-level citations.

---

## 2. Key Features
- **Official Knowledge Base**: Indexed official PDFs from the World Health Organization (WHO), Ministry of Health & Family Welfare (MoHFW), National Health Mission (NHM), and UNICEF.
- **Strict Chunking Baseline**: Recursive Character Text Splitting ($800$ characters, $150$ overlap) preserving syntactic boundaries.
- **Multilingual Semantic Embeddings**: Powered by `intfloat/multilingual-e5-small` ($384$ dimensions) with proper `query:` and `passage:` prefixing.
- **Exact Cosine Similarity Retrieval**: Normalized embeddings paired with FAISS `IndexFlatIP`.
- **Healthcare Safety Guard**:
  - Automatic emergency detection with immediate escalation to **National Emergency Services (112)**.
  - Rejection of prescription and diagnostic queries.
  - Refusal of ungrounded or out-of-domain medical queries.
- **Multi-lingual Support**: Handles English, Hindi, and Hinglish queries seamlessly.
- **Interactive Streamlit Frontend**:
  - **Healthcare Assistant**: Conversational UI with clickable citations and expandable evidence.
  - **Knowledge Base**: Verified repository metadata with an Unverified Community Document upload pipeline.
  - **RAG Pipeline Visualizer**: Live execution inspection (latencies, vector dimensions, raw cosine scores, context prompts).
  - **Chunking & Evaluation Lab**: Real empirical benchmark tables and interactive chunk/overlap inspector.
- **Dual Generation Modes**: Integrates with local Ollama (`llama3.2:3b`) when online, with an automatic fallback to an explicitly labeled **Retrieval-Only Synthesis Mode**.

---

## 3. System Architecture

### High-Level Architecture
```mermaid
graph TD
    User([User Question<br/>EN / HI / Hinglish]) --> SafetyCheck{Safety Guard<br/>Emergency / Out-of-Domain?}
    SafetyCheck -->|Emergency Detected| Escalate[🚨 Immediate Escalation<br/>Call 112 / Ambulance]
    SafetyCheck -->|Safe Query| Embedder[Multilingual E5 Small<br/>query: Prefix]
    Embedder --> VectorSearch[FAISS IndexFlatIP<br/>Cosine Similarity]
    VectorSearch --> Chunks[(Official Healthcare<br/>Knowledge Base Chunks)]
    Chunks --> TopK[Top-4 Grounded Chunks]
    TopK --> ContextBuilder[Context & Citation<br/>Builder [Source 1..K]]
    ContextBuilder --> LLMCheck{Local Ollama<br/>Available?}
    LLMCheck -->|Online| Ollama[Llama 3.2 3B LLM<br/>Temperature 0.2]
    LLMCheck -->|Offline| Extractive[Retrieval-Only Evidence<br/>Synthesis Engine]
    Ollama --> FinalAnswer[Evidence-Backed Answer<br/>+ Clickable Citations]
    Extractive --> FinalAnswer
    FinalAnswer --> StreamlitUI([Streamlit Emerald<br/>Dashboard Interface])
```

### Document Ingestion Pipeline
```mermaid
flowchart LR
    PDFs[Official PDFs<br/>WHO / MoHFW / UNICEF] --> PyMuPDF[PyMuPDF Text<br/>Extraction]
    PyMuPDF --> Cleaner[Text Cleaning &<br/>Normalizing]
    Cleaner --> RecursiveSplit[Recursive Character<br/>Text Splitter<br/>800 chars / 150 overlap]
    RecursiveSplit --> E5[intfloat/multilingual-e5-small<br/>passage: Prefix + L2 Norm]
    E5 --> FAISS[FAISS IndexFlatIP<br/>Local Vectorstore]
```

---

## 4. Technology Stack
- **Language**: Python 3.11
- **RAG Framework**: LangChain Core / LangChain Text Splitters
- **PDF Extraction**: PyMuPDF (`pymupdf>=1.24.0`)
- **Text Splitter**: `RecursiveCharacterTextSplitter`
- **Embedding Model**: `intfloat/multilingual-e5-small` (HuggingFace Sentence-Transformers, 384-dim)
- **Vector Index**: FAISS-CPU (`faiss.IndexFlatIP`)
- **Similarity Metric**: Cosine Similarity via Inner Product of L2-normalized embeddings
- **Local LLM**: Ollama with Llama 3.2 3B
- **Frontend Dashboard**: Streamlit (Emerald Green & Deep Slate Healthcare theme)
- **Automated Testing**: Pytest

---

## 5. Installation & Setup

1. **Clone / Navigate to Directory**:
   ```bash
   cd urban-health-rag
   ```

2. **Create Python 3.11 Virtual Environment**:
   ```bash
   uv venv --python 3.11 .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 6. Ollama & Model Setup (Optional for Full LLM Generation)
The project supports full generative answers via Ollama or transparent extractive synthesis if Ollama is not installed:

1. **Install Ollama** (if not already installed):
   Download from [ollama.ai](https://ollama.ai) or install via Homebrew on macOS:
   ```bash
   brew install ollama
   ```

2. **Pull Llama 3.2 3B**:
   ```bash
   ollama pull llama3.2:3b
   ```

3. **Start Ollama Daemon**:
   ```bash
   ollama serve
   ```
*If Ollama is not running, the application automatically switches to **Retrieval-Only Mode**, displaying verified document passages directly.*

---

## 7. Document Ingestion
To extract and index the official healthcare documents into the local FAISS index:

```bash
# Run default ingestion (Recursive-800-150 baseline)
.venv/bin/python scripts/ingest.py

# Or ingest all 4 chunking configurations for comparative experiments:
.venv/bin/python scripts/ingest.py --all
```

---

## 8. Running the Application
Launch the interactive Streamlit dashboard:

```bash
.venv/bin/streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 9. Running Evaluations & Benchmarks
Execute the empirical chunking comparison and safety evaluation across 21 manually verified test queries:

```bash
.venv/bin/python scripts/evaluate.py
```
Results will be output to console and persisted in:
- `results/chunking_evaluation_results.csv`
- `results/chunking_evaluation_results.json`
- `results/safety_test_results.json`

### Summary of Actual Experimental Results:
| Configuration | Method | Chunk Size | Overlap | Total Chunks | Avg Length | Hit Rate@4 | Recall@4 | MRR | Latency (ms) | Citation Correctness |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-800-0 | Fixed | 800 | 0 | 3,766 | 689.7 | 1.0000 | 1.0000 | 0.9118 | 25.82 ms | 100.0% |
| Recursive-500-100 | Recursive | 500 | 100 | 7,044 | 421.9 | 1.0000 | 1.0000 | 0.9412 | 8.66 ms | 100.0% |
| **Recursive-800-150** | **Recursive** | **800** | **150** | **4,287** | **675.0** | **1.0000** | **1.0000** | **0.9706** | **8.09 ms** | **100.0%** |
| Recursive-1200-200 | Recursive | 1200 | 200 | 2,960 | 972.8 | 1.0000 | 1.0000 | 0.9608 | 8.40 ms | 100.0% |

---

## 10. Running Automated Tests
Run the comprehensive Pytest suite:

```bash
PYTHONPATH=. .venv/bin/pytest tests/
```
Output:
```text
tests/test_chunking.py ..                                                [ 25%]
tests/test_citations.py .                                                [ 37%]
tests/test_retrieval.py ..                                               [ 62%]
tests/test_safety.py ...                                                 [100%]
======================== 8 passed in 10.24s ========================
```

---

## 11. Project Structure
```text
urban-health-rag/
├── app.py                      # Main Streamlit multi-tab application
├── config.py                   # Centralized configuration & constants
├── requirements.txt            # Python dependencies
├── README.md                   # Complete system documentation
├── .gitignore                  # Git ignore rules
│
├── data/
│   ├── documents/              # Official healthcare PDF documents
│   └── sources.json            # Official document metadata & source URLs
│
├── vectorstore/                # Local persistent FAISS indices
│   ├── default_index/
│   ├── eval_index_Fixed-800-0/
│   ├── eval_index_Recursive-500-100/
│   ├── eval_index_Recursive-800-150/
│   └── eval_index_Recursive-1200-200/
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py      # PyMuPDF extraction & text cleaning
│   ├── chunking.py             # Recursive & Fixed text splitting logic
│   ├── embeddings.py           # intfloat/multilingual-e5-small embedding manager
│   ├── retrieval.py            # FAISS vector store & cosine similarity search
│   ├── generation.py           # Context construction, citations, Ollama/fallback
│   ├── safety.py               # Emergency detection & healthcare guardrails
│   └── evaluation_dataset.py   # 21 manually verified evaluation queries
│
├── scripts/
│   ├── fetch_official_repository.py # Downloads official WHO/MoHFW PDFs
│   ├── ingest.py               # Ingestion pipeline entrypoint
│   └── evaluate.py             # Empirical chunking benchmark script
│
├── tests/
│   ├── test_chunking.py        # Chunking boundary tests
│   ├── test_retrieval.py       # FAISS cosine retrieval & multilingual tests
│   ├── test_safety.py          # Emergency (112) & unsupported query tests
│   └── test_citations.py       # Bracketed citation mapping tests
│
├── results/
│   ├── chunking_evaluation_results.csv # Empirical benchmark CSV
│   ├── chunking_evaluation_results.json# Detailed metrics JSON
│   ├── evaluation_questions.json       # Benchmark questions dataset
│   └── safety_test_results.json        # Safety test evaluation output
│
└── docs/
    ├── assignment_report.md    # 27-chapter university academic report
    ├── viva_questions.md       # 20 comprehensive viva questions & answers
    └── demo_script.md          # 2-minute oral presentation script
```

---

## 12. Academic Deliverables
- [Comprehensive Academic Report](docs/assignment_report.md)
- [Viva Voce Questions & Answers](docs/viva_questions.md)
- [Two-Minute Demonstration Script](docs/demo_script.md)

---

## 13. Limitations
1. **Educational Boundary**: Urban Health AI provides public health educational guidance only. It cannot conduct clinical assessments, prescribe drugs, or interpret diagnostic lab reports.
2. **Local Hardware Constraints**: Generating answers via Ollama requires local CPU/GPU compute; when Ollama is offline, the system transparently utilizes extractive synthesis.
3. **Static Official Snapshots**: The knowledge base represents a snapshot of official guidelines and requires scheduled ingestion runs to incorporate emerging epidemiological advisories.
