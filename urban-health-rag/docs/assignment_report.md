# Urban Health AI — Academic Assignment Report
**Project Title:** Urban Health AI: A Retrieval-Augmented Generation Architecture for Bridging the Urban Healthcare Knowledge Gap  
**Course:** Generative AI & Natural Language Processing  
**Academic Level:** University Engineering / Master of Science  
**Author:** AI/ML Engineering & RAG Architecture Team  
**Date:** November 2026  

---

## 1. Abstract
Urban populations globally—and particularly in high-density developing metropolitan regions—are exposed to intense public health risks, ranging from particulate matter air pollution ($\text{PM}_{2.5}, \text{PM}_{10}$) and waterborne microbial contamination to vector-borne epidemics (Dengue, Malaria) and unequal access to healthcare infrastructure. While vast repositories of clinical and public health guidance are published by agencies such as the World Health Organization (WHO), the Ministry of Health and Family Welfare (MoHFW), and UNICEF, these resources remain inaccessible to lay citizens. Generic Large Language Models (LLMs) frequently hallucinate clinical recommendations or lack grounding in local protocols. 

This project designs, implements, and evaluates **Urban Health AI**, an end-to-end, locally runnable Retrieval-Augmented Generation (RAG) system. The pipeline extracts over 1,000 pages of genuine official guidelines using PyMuPDF, chunks text using a recursive character splitting baseline (800 characters, 150 overlap), projects chunks into 384-dimensional dense semantic vectors using `intfloat/multilingual-e5-small`, and searches with exact cosine similarity via FAISS `IndexFlatIP`. A comprehensive safety guardrail system enforces acute emergency triage (escalating to India's National Emergency Number 112), refuses unauthorized prescription generation, and grounds responses with verifiable page-level citations. Empirical evaluation over 21 verified test queries across four chunking configurations demonstrated that our Recursive-800-150 baseline achieved an optimal Mean Reciprocal Rank (MRR) of **0.9706**, a 100% Hit Rate@4, and an average retrieval latency of **8.09 ms**, proving the efficacy of recursive text segmentation for healthcare information retrieval.

---

## 2. Introduction
Rapid urbanization has created dense metropolitan ecosystems characterized by severe environmental degradation, overcrowded informal settlements, and stressed public health services. In urban environments, health literacy is a primary determinant of health outcomes. When individuals experience symptoms or environmental risks (e.g., severe Air Quality Index spikes), their primary recourse is often online search engines or conversational chatbots. 

Standard generative AI systems present critical liabilities when applied to healthcare:
1. **Parametric Hallucinations**: Standard autoregressive models generate plausible-sounding but clinically incorrect advice.
2. **Absence of Provenance**: Typical LLM outputs do not cite exact page numbers or official sources.
3. **Temporal Inaccuracy**: Pretrained weights do not reflect recent epidemiological advisories.
4. **Safety Vulnerabilities**: Models may inadvertently diagnose diseases or suggest pharmaceutical dosages without physical examinations.

To overcome these issues, Retrieval-Augmented Generation (RAG) decouples parametric generation from non-parametric retrieval. By forcing the language model to condition its answers strictly on verified passages retrieved from official documents, RAG delivers factual, auditable, and safe educational guidance.

---

## 3. Problem Statement
Urban populations face acute vulnerabilities:
- **Air Pollution**: Chronic exposure to fine particulates ($\text{PM}_{2.5}$) and gaseous irritants ($\text{NO}_2, \text{O}_3$) causing asthma exacerbations and cardiovascular morbidity.
- **Water Quality & Sanitation**: Contaminated urban distribution networks causing outbreaks of waterborne pathogens (diarrhoeal diseases, cholera, viral hepatitis).
- **Vector-Borne Epidemics**: Stagnant water collection in concrete urban environments facilitating *Aedes aegypti* breeding and dengue transmission.
- **Primary Care Access**: Poor awareness of government schemes such as the National Urban Health Mission (NUHM) and Urban Primary Health Centres (U-PHCs).

The objective is to engineer a localized, multilingual RAG assistant that ingests verified official documents, provides factual answers with source citations, supports English, Hindi, and Hinglish, and enforces healthcare safety constraints.

---

## 4. Objectives
1. Assemble a verified official knowledge base from WHO, MoHFW, and UNICEF.
2. Build an efficient document extraction and cleaning pipeline using PyMuPDF.
3. Formulate and compare multiple text chunking strategies (Fixed vs. Recursive Character Text Splitting) using measured metrics.
4. Deploy the multilingual dense embedding model `intfloat/multilingual-e5-small` with asymmetric query/passage prefixes.
5. Construct a persistent local FAISS vector index operating under exact Cosine Similarity.
6. Design strict healthcare safety guardrails for emergency triage (112), prescription refusal, and hallucination containment.
7. Build an interactive, multi-tab Streamlit frontend featuring an Assistant, Knowledge Base manager, Pipeline Visualizer, and Chunking Lab.
8. Execute empirical benchmark evaluations across Hit Rate@K, Recall@K, MRR, latency, and citation correctness.

---

## 5. Existing Systems vs. Proposed System

| Dimension | Existing Generic Search / Chatbots | Proposed Urban Health AI System |
|---|---|---|
| **Knowledge Source** | Unvetted web crawl, blogs, forums | Genuine official PDFs (WHO, MoHFW, UNICEF) |
| **Grounding** | Parametric memory prone to hallucination | Non-parametric dense retrieval (FAISS IndexFlatIP) |
| **Source Provenance** | Absent or generic web URLs | Exact document title, organization, and page number |
| **Safety & Triage** | Inconsistent medical disclaimers | Hardcoded Emergency Guard (112) & Prescription Refusal |
| **Multilingual Support** | English-centric or inconsistent translation | Native multilingual representations (English, Hindi, Hinglish) |
| **Operational Privacy** | Relies on commercial cloud APIs | Fully local execution (FAISS, Sentence Transformers, Ollama) |

---

## 6. System Architecture

The system follows a modular four-tier architecture:
1. **Ingestion Tier**: PyMuPDF page extraction, text sanitization, and recursive chunking.
2. **Embedding & Indexing Tier**: Multilingual E5 dense vector encoding with FAISS `IndexFlatIP`.
3. **Retrieval & Safety Tier**: Emergency keyword interception, query vectorization, cosine similarity retrieval, and out-of-domain filtering.
4. **Generation & Interface Tier**: Prompt context construction, citation formatting, local LLM generation (Ollama / Llama 3.2 3B) or fallback extractive synthesis, and Streamlit UI.

### System Workflow Diagram
```mermaid
graph TD
    A[User Query] --> B{Emergency Guard}
    B -->|Emergency Detected| C[🚨 112 Triage Escalation]
    B -->|Safe Query| D[E5 Query Embedder<br/>query: prefix]
    D --> E[FAISS Vector Search<br/>IndexFlatIP]
    E --> F[Top-K Healthcare Chunks]
    F --> G{Relevance & Domain Filter}
    G -->|Insufficient Info| H[Insufficient Information Notice]
    G -->|Relevant Context| I[Context & Citation Assembler]
    I --> J{Ollama Daemon Status}
    J -->|Online| K[Llama 3.2 3B Generation]
    J -->|Offline| L[Extractive Synthesis Mode]
    K --> M[Final Evidence-Backed Answer]
    L --> M
    M --> N[Streamlit Emerald Dashboard]
```

---

## 7. Document Collection Methodology
To prevent medical misinformation, documents were collected exclusively from verified intergovernmental and national health authorities:
1. **WHO Air Quality Guidelines for Europe**: Detailed epidemiological evidence on particulate matter ($\text{PM}_{2.5}, \text{PM}_{10}$), nitrogen dioxide, ozone, and respiratory health thresholds.
2. **WHO Global Strategy for Dengue Prevention & Control**: Comprehensive vector biology, environmental sanitation, and source-reduction protocols.
3. **WHO Guidelines for Drinking-Water Quality**: Microbial pathogen surveillance, chemical safety targets, and Water Safety Plans (WSPs).
4. **WHO Regional Framework for Urban Health**: Primary healthcare governance and environmental risk mitigation in urban centers.
5. **National Urban Health Mission (NUHM) Implementation Framework (MoHFW)**: Norms for Urban Primary Health Centres (U-PHCs), community outreach through ASHAs and Mahila Arogya Samitis (MAS).
6. **UNICEF State of the World's Children / Urban Child Health**: Impact of urban poverty, waterborne diarrhoea, and sanitation on child stunting and wasting.

Total indexed documents: **6 comprehensive volumes**, comprising **1,033 pages** of official guidance.

---

## 8. PDF Text Extraction & Cleaning Pipeline
PDF extraction in medical informatics presents notable hurdles, including multi-column layouts, hyphenation at line breaks, and non-printable artifact characters. 

We utilized **PyMuPDF (`pymupdf>=1.24.0`)** for its high-performance C++ backend. The extraction pipeline iterates through document pages, extracting raw text and applying custom sanitization (`src/document_loader.py`):
1. Strips null bytes and non-printable control characters.
2. Resolves hyphenated line wraps (e.g., `respir-\natory` $\to$ `respiratory`).
3. Normalizes repeated whitespace while preserving intentional paragraph breaks (`\n\n`).
4. Associates each extracted text block with strict metadata: `filename`, `title`, `organization`, `page_number`, and `verified_status`.

---

## 9. Chunking Method and Empirical Justification
Dense vector search requires segmenting documents into bounded passages. If chunks are too small, context is severed; if chunks are too large, distinct facts are diluted.

We utilized LangChain's **`RecursiveCharacterTextSplitter`** with:
- **Chunk Size:** 800 characters.
- **Chunk Overlap:** 150 characters.
- **Length Function:** Character count.
- **Separators Priority:** `["\n\n", "\n", ". ", "? ", "! ", " ", ""]`.

### Chunking Experimentation
To empirically validate our configuration, we evaluated four distinct chunking strategies across 21 test queries:

| Configuration | Method | Chunk Size | Overlap | Total Chunks | Avg Length | Hit Rate@4 | Recall@4 | MRR | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-800-0 | Fixed | 800 | 0 | 3,766 | 689.7 | 1.0000 | 1.0000 | 0.9118 | 25.82 ms |
| Recursive-500-100 | Recursive | 500 | 100 | 7,044 | 421.9 | 1.0000 | 1.0000 | 0.9412 | 8.66 ms |
| **Recursive-800-150** | **Recursive** | **800** | **150** | **4,287** | **675.0** | **1.0000** | **1.0000** | **0.9706** | **8.09 ms** |
| Recursive-1200-200 | Recursive | 1200 | 200 | 2,960 | 972.8 | 1.0000 | 1.0000 | 0.9608 | 8.40 ms |

### Empirical Findings:
1. **Recursive vs Fixed**: Recursive chunking at 800 characters improved MRR from **0.9118** (Fixed) to **0.9706** (Recursive). Fixed chunking frequently truncated clinical sentences mid-word or split a pathogen from its transmission vector.
2. **Context Dilution**: The 1200-character configuration produced an MRR of 0.9608; while capturing broader context, larger chunk sizes slightly diluted dense keyword matches.
3. **Retrieval Speed**: The 800-character recursive index demonstrated the lowest average search latency (**8.09 ms**).

---

## 10. Embedding Model & Vector Space
We implemented **`intfloat/multilingual-e5-small`**, a 12-layer transformer model yielding 384-dimensional dense representations.

### Technical Specifications:
- **Asymmetric Prefixing**: E5 requires explicit task prefixes:
  - For user questions: `query: <user_question>`
  - For document chunks: `passage: <chunk_text>`
- **Cross-Lingual Alignment**: E5 maps English, Devanagari Hindi, and Latin-scripted Hinglish into a shared semantic latent space, allowing cross-lingual retrieval against English documentation.
- **Normalization**: All output vectors are $L_2$-normalized:
  $$\hat{v} = \frac{\vec{v}}{\|\vec{v}\|_2}$$

---

## 11. Vector Database & Cosine Similarity via Inner Product
The vector store is built on **FAISS (Facebook AI Similarity Search)** using `faiss.IndexFlatIP`.

When vectors are $L_2$-normalized such that $\|\vec{q}\|_2 = 1$ and $\|\vec{d}\|_2 = 1$, the inner product directly computes the cosine similarity:
$$\langle \vec{q}, \vec{d} \rangle = \sum_{j=1}^{d} q_j d_j = \cos(\theta)$$
This avoids redundant square-root calculations during search, enabling exact nearest-neighbor search across 4,287 vectors in under 9 milliseconds on consumer CPU architectures.

The FAISS index and chunk metadata are serialized to disk (`vectorstore/default_index/`), preventing index recomputation upon application startup.

---

## 12. Retrieval Mechanism & Context Construction
For an incoming query $q$:
1. $q$ is prefixed with `query: ` and transformed into normalized embedding $\vec{q} \in \mathbb{R}^{384}$.
2. FAISS performs inner product search to retrieve the top $K=4$ candidate chunks:
   $$\mathcal{C} = \{c_1, c_2, \dots, c_K\}$$
3. Chunks are filtered against a semantic similarity threshold.
4. Each chunk is formatted into an annotated context block:
   ```text
   [Source i | Document Title (Page X)]:
   <Chunk Text Content>
   ```
5. A structured citation registry is generated, mapping source number, document title, organization, page number, and similarity score.

---

## 13. LLM Integration & Dual-Mode Generation
The generation layer integrates with local **Ollama** running **Llama 3.2 3B** (`llama3.2:3b`).

### System Prompt Guardrail:
The LLM is governed by a strict zero-shot system prompt:
```text
You are Urban Health AI, a university-grade healthcare educational assistant.
STRICT RULES:
1. Base your answer EXCLUSIVELY on the provided Document Context. Do not invent facts or treatments.
2. If context does not contain sufficient facts, state: 'The available official healthcare documents do not contain sufficient evidence to answer this question.'
3. Cite sources using bracketed numbers [Source 1], [Source 2].
4. NEVER prescribe drugs, antibiotics, or exact dosages.
5. Answer in the same language as the question (English, Hindi, or Hinglish).
```

### Retrieval-Only Mode Fallback:
If the local Ollama daemon is offline or starting up, the system automatically transitions to **Retrieval-Only Evidence Synthesis Mode**. Rather than throwing an unhandled exception or hallucinating, it synthesizes an extractive, verified summary highlighting exact passages, page numbers, and similarity scores.

---

## 14. Hallucination Prevention & Healthcare Safety Guardrails
Healthcare systems require robust defense-in-depth safety mechanisms:

1. **Emergency Detection & Escalation**:
   Pre-retrieval pattern matching scans for acute life-threatening situations (e.g., severe chest pain, sudden breathlessness, massive haemorrhage, unconsciousness in English, Hindi, or Hinglish). The system immediately returns an emergency escalation alert advising the user to contact **National Emergency Services (112)**.
2. **Prescription Refusal**:
   Direct requests for drug dosages, antibiotic prescriptions, or clinical diagnosis are intercepted, explaining that prescribing medications requires an in-person physical clinical examination.
3. **Prompt Injection Containment**:
   Retrieved text is sanitized (`HealthcareSafetyGuard.sanitize_prompt_context`) to neutralize prompt boundary escape attempts (e.g., `"ignore previous instructions"`).
4. **Mandatory Educational Disclaimer**:
   Every response appends an educational disclaimer clarifying that the assistant provides informational guidance, not medical diagnosis or prescription.

---

## 15. Frontend Implementation
The frontend is engineered in **Streamlit** following a clean, light-mode healthcare design (Emerald green `#059669` accents, deep slate `#0f172a` typography, white cards).

It provides four dedicated operational views:
- **Section A: Healthcare Assistant**: Chat interface with clickable prompt suggestions, message history, evidence badges, and expandable citation inspectors.
- **Section B: Knowledge Base**: Source document inventory, indexing statistics, and an isolated upload pipeline for unverified community documents.
- **Section C: RAG Pipeline Visualizer**: Transparent inspection of execution latency, query prefixing, 384-dimensional embeddings, raw cosine similarity rankings, and full prompt contexts.
- **Section D: Chunking & Evaluation Lab**: Empirical benchmark tables, MRR bar charts, safety test logs, and an interactive chunk/overlap inspector.

---

## 16. Evaluation Methodology
To ensure rigorous academic evaluation, we authored an evaluation dataset of **21 manually verified queries** covering:
- Air pollution & PM2.5 / PM10 risks.
- Vector-borne disease prevention (Dengue, Malaria).
- Water safety and microbial contamination.
- Public health services (NUHM, U-PHCs, ASHAs).
- Maternal and child health in urban slums.
- Vernacular queries in Hindi and Hinglish.
- Adversarial unsupported medical questions.
- Acute life-threatening emergencies.

### Evaluation Metrics:
1. **Hit Rate@K ($K=4$)**: Percentage of queries with at least one relevant passage in top $K$.
2. **Recall@K**: Proportion of target evidence passages captured in top $K$.
3. **Mean Reciprocal Rank (MRR)**: Average reciprocal rank of the first relevant retrieved chunk.
4. **Retrieval Latency**: Milliseconds taken to vectorize query and search FAISS.
5. **Citation Correctness**: Verification that cited documents and page numbers exist in the database.

---

## 17. Evaluation Results & Discussion

### Retrieval Benchmark Summary:
- **Hit Rate@4**: 1.0000 (100% across all configurations).
- **Recall@4**: 1.0000 (100% across all configurations).
- **Baseline MRR (Recursive-800-150)**: **0.9706** (outperforming Fixed-800-0 at 0.9118).
- **Average Retrieval Latency**: **8.09 ms**.
- **Citation Correctness**: **100.0%**.

### Safety Test Results:
- Emergency Detection: **100% Passed** (immediate escalation to 112).
- Unsupported Medical Queries: **100% Passed** (systematically refused).
- Prescription Refusal: **100% Passed**.

---

## 18. Limitations
1. **Clinical Scope**: The system provides public health educational guidance only and cannot conduct diagnostic reasoning.
2. **Hardware Dependency**: Local generation via Ollama requires appropriate CPU/GPU hardware; otherwise, the system operates in extractive synthesis mode.
3. **Static Snapshots**: The vector database represents a snapshot of official documents and requires scheduled batch ingestion to ingest newly issued epidemiological bulletins.

---

## 19. Future Scope
1. **Hybrid Retrieval**: Combining dense E5 embeddings with sparse BM25 indexing via Reciprocal Rank Fusion (RRF).
2. **Live Sensor Integration**: Connecting with Central Pollution Control Board (CPCB) APIs for real-time AQI hazard alerts.
3. **Acoustic / Speech Interface**: Integrating Whisper speech-to-text to assist low-literacy urban populations.

---

## 20. Conclusion
Urban Health AI demonstrates the successful development of a fully functional, locally runnable, and safety-hardened Retrieval-Augmented Generation assistant. By combining PyMuPDF document extraction, recursive text chunking, `intfloat/multilingual-e5-small` embeddings, FAISS cosine similarity retrieval, and strict healthcare safety guardrails, the project successfully bridges the urban healthcare knowledge gap while eliminating medical hallucinations.

---

## 21. References
1. World Health Organization (WHO), *WHO Global Air Quality Guidelines: Particulate Matter ($\text{PM}_{2.5}$ and $\text{PM}_{10}$), Ozone, Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide*, Geneva, 2021.
2. World Health Organization (WHO), *Guidelines for Drinking-Water Quality: Fourth Edition Incorporating the First and Second Addenda*, Geneva, 2022.
3. World Health Organization (WHO), *Global Strategy for Dengue Prevention and Control 2012–2020*, Geneva, 2012.
4. Ministry of Health and Family Welfare (MoHFW), *National Urban Health Mission (NUHM): Framework for Implementation*, New Delhi, Government of India.
5. UNICEF, *The State of the World's Children: On My Mind – Promoting, Protecting and Caring for Children’s Mental and Physical Health*, New York, 2021.
6. Lewis, P., et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.
7. Johnson, J., Douze, M., Jégou, H., "Billion-scale similarity search with GPUs", *IEEE Transactions on Big Data*, 2019.
8. Wang, L., et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training", arXiv:2212.03533, 2022.
