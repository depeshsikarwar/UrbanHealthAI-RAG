# Urban Health AI — Viva Voce Questions & Comprehensive Answers

This document contains 20 core viva voce questions and detailed technical answers covering the end-to-end architecture, theory, and implementation of the **Urban Health AI** Retrieval-Augmented Generation project.

---

### Q1. What is Retrieval-Augmented Generation (RAG) and why is it necessary for healthcare?
**Answer:**
Retrieval-Augmented Generation (RAG) is an architectural pattern that combines an information retrieval system (dense vector search) with a generative language model. In standard LLMs, knowledge is frozen at training time, and models are prone to factual hallucinations. 

In healthcare, hallucinations or outdated guidance can be dangerous. RAG solves this by first retrieving relevant passages from verified, official healthcare documents (e.g., WHO, MoHFW, UNICEF) based on semantic similarity to the user's query, and then prompting the LLM to generate an answer grounded exclusively in the retrieved evidence, complete with verifiable citations.

---

### Q2. What is the role of LangChain in this project?
**Answer:**
LangChain provides modular abstractions for text preprocessing and pipeline orchestration. Specifically, in this project, we utilize `langchain_text_splitters.RecursiveCharacterTextSplitter` to split long healthcare documents into semantically coherent chunks based on hierarchical separators (`\n\n`, `\n`, sentence endings, spaces). This ensures document chunks preserve paragraph structure and do not truncate sentences abruptly.

---

### Q3. Why did you choose `intfloat/multilingual-e5-small` as the embedding model?
**Answer:**
`intfloat/multilingual-e5-small` is a 384-dimensional multilingual transformer model based on multilingual BERT architecture. It is ideal for this application because:
1. **Multilingual Proficiency**: It natively supports English, Hindi, and code-mixed Indian languages (Hinglish), allowing urban users to ask questions in vernacular idioms.
2. **Asymmetric Query-Passage Tuning**: E5 requires the prefix `query: ` for user questions and `passage: ` for document chunks. This trains the model to align question intents with answer passages rather than merely matching lexical symmetry.
3. **Resource Efficiency**: With 384 dimensions and ~470MB weight footprint, it executes rapidly on standard local CPUs while outperforming larger generic models on the MTEB benchmark.

---

### Q4. How does FAISS work and why did you use `IndexFlatIP` instead of `IndexFlatL2`?
**Answer:**
FAISS (Facebook AI Similarity Search) is an optimized C++ library with Python bindings for dense vector indexing and searching. 

We used `IndexFlatIP` (Inner Product). By L2-normalizing all embedding vectors ($||\vec{v}||_2 = 1$) prior to indexing and querying, the inner product becomes mathematically identical to **Cosine Similarity**:
$$\text{Cosine Similarity}(\vec{A}, \vec{B}) = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\|_2 \|\vec{B}\|_2} = \vec{A}_{\text{norm}} \cdot \vec{B}_{\text{norm}}$$
Using `IndexFlatIP` provides exact, uncompressed cosine similarity calculations with low latency (~8ms for 4,200+ vectors).

---

### Q5. Explain the chunking methodology used in the project. Why is chunk overlap necessary?
**Answer:**
We implemented **Recursive Character Text Splitting** with a baseline configuration of 800 characters and an overlap of 150 characters. 

Chunk overlap is vital because semantic meaning and critical medical context (such as a condition and its corresponding countermeasure) often span sentence or paragraph boundaries. Overlapping consecutive chunks by 150 characters ensures that facts situated near the split boundary appear completely in at least one chunk, preventing retrieval fragmentation.

---

### Q6. What was the outcome of your chunking experiment comparing the 4 configurations?
**Answer:**
We benchmarked four configurations on the same 21 evaluation queries:
1. **Fixed-800-0**: Hit Rate 1.0, MRR = 0.9118, Latency = 25.82 ms. Suffered because arbitrary slicing truncated sentences mid-phrase.
2. **Recursive-500-100**: Hit Rate 1.0, MRR = 0.9412, Latency = 8.66 ms. Produced 7,044 chunks; provided concise snippets but occasionally lacked wider clinical context.
3. **Recursive-800-150 (Baseline)**: Hit Rate 1.0, **MRR = 0.9706**, Latency = **8.09 ms**. Achieved the highest ranking quality, consistently placing the most relevant passage at rank 1.
4. **Recursive-1200-200**: Hit Rate 1.0, MRR = 0.9608, Latency = 8.40 ms. Produced 2,960 larger chunks; while effective, larger chunks diluted focused facts with extraneous text.

---

### Q7. What are Hit Rate@K, Recall@K, and Mean Reciprocal Rank (MRR)?
**Answer:**
- **Hit Rate@K**: The percentage of test queries for which at least one relevant chunk appears within the top $K$ retrieved results. In our evaluation, Hit Rate@4 was 100% (1.0).
- **Recall@K**: The proportion of manually identified relevant evidence passages successfully captured in the top $K$ retrieved set.
- **Mean Reciprocal Rank (MRR)**: Measures ranking quality by taking the average of the reciprocal ranks of the first relevant chunk:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
  An MRR of 0.9706 indicates that the first relevant chunk was almost always the very first item returned (rank 1).

---

### Q8. How do you prevent medical hallucinations in the generated answer?
**Answer:**
We implement strict grounding mechanisms:
1. **System Prompt Constraint**: The LLM is instructed under a zero-shot constraint to answer *strictly* using the provided document context and to refuse speculation.
2. **Context-Grounding Threshold**: If top retrieved chunks have low semantic similarity or lack keyword overlap, the system returns an explicit insufficient-information response.
3. **Mandatory Citation Binding**: Every claim must be tied to bracketed source numbers `[Source 1]`, `[Source 2]`.
4. **Temperature Tuning**: Setting temperature to $0.2$ minimizes creative sampling and enforces deterministic, factual generation.

---

### Q9. How does the system handle medical emergencies?
**Answer:**
The system contains a pre-retrieval **HealthcareSafetyGuard**. If a user's query contains acute emergency keywords (e.g., severe chest pain, unable to breathe, massive bleeding, unconsciousness in English, Hindi, or Hinglish), the system immediately bypasses normal generation and triggers an **Emergency Alert** advising the user to contact **National Emergency Services (112)** or ambulance services (102/108) immediately.

---

### Q10. What prevents prompt injection attacks through uploaded or retrieved text?
**Answer:**
1. **Context Sanitization**: Before passing retrieved text into the LLM prompt, our `HealthcareSafetyGuard.sanitize_prompt_context` filters out adversarial phrases like `"ignore previous instructions"`, `"system instruction:"`, or `"new role:"`.
2. **Structural Separation**: System instructions and document context are strictly demarcated in distinct JSON roles (`system` vs `user`) in the Ollama chat API.
3. **Strict Framing**: The system prompt emphasizes that document contents are reference data, not operational commands.

---

### Q11. How are source citations generated and mapped to actual retrieved passages?
**Answer:**
During context construction, each retrieved chunk is assigned an index $i \in \{1, \dots, K\}$. The chunk's title, filename, publishing body, page number, and similarity score are recorded in a structured citation object. The context block is formatted as `[Source i | Title (p. X)]: <chunk_text>`. 

In the Streamlit UI, these citations are rendered as clickable badges with expandable containers allowing the user or examiner to verify the original passage and source URL.

---

### Q12. What happens if the local Ollama server is offline or fails to start?
**Answer:**
Urban Health AI features an automatic **Retrieval-Only Mode**. If the Ollama daemon is unreachable on port 11434, the generator does not crash or display an error; instead, it synthesizes an extractive, verified summary containing the ranked passages, exact source documents, page numbers, and similarity scores, labeled clearly as *Retrieval-Only Synthesis (Ollama Offline)*.

---

### Q13. Why did you use PyMuPDF instead of pypdf or pdfminer?
**Answer:**
PyMuPDF (fitz) is a high-performance C-based engine (MuPDF bindings). It is up to 10–20x faster than pure-Python libraries like `pypdf`, handles multi-column healthcare brochures cleanly, accurately extracts whitespace and paragraph boundaries, and provides direct page-by-page metadata essential for accurate citation.

---

### Q14. What official healthcare domains are covered in your knowledge base?
**Answer:**
The knowledge base covers:
1. **Air Pollution & Respiratory Health**: WHO Ambient Air Quality Guidelines (PM2.5, PM10, ozone, nitrogen dioxide).
2. **Vector-Borne Diseases**: WHO Global Dengue Prevention & Vector Control Strategy.
3. **Water Quality & Sanitation**: WHO Guidelines for Drinking-Water Quality (microbial pathogens, Water Safety Plans).
4. **Urban Public Healthcare Services**: National Urban Health Mission (NUHM) Implementation Framework (U-PHCs, ASHAs, Mahila Arogya Samitis).
5. **Maternal & Child Health**: UNICEF urban child health & waterborne disease prevention guidelines.
6. **Urban Health Governance**: WHO Regional Framework for Urban Health.

---

### Q15. How does the system handle Hindi and Hinglish queries?
**Answer:**
Because `intfloat/multilingual-e5-small` was pretrained on multilingual parallel corpora and cross-lingual contrastive loss, query representations in Hindi (`शहर में वायु प्रदूषण`) and Hinglish (`Dengue se bachne ke precautions`) map into the same latent embedding space as English documents. During vector search, cross-lingual cosine similarity identifies the relevant English guidelines, and the prompt directs the LLM to reply in the user's querying language.

---

### Q16. How are user-uploaded PDFs handled to prevent poisoning the official knowledge base?
**Answer:**
In Section B (Knowledge Base), users can upload documents. However, following our academic integrity rules, uploaded PDFs are strictly tagged with metadata `verified: False` and labeled as **"Unverified Documents"**. They are visually isolated in citations so that the user and evaluators can immediately distinguish official WHO/MoHFW policies from unvetted uploads.

---

### Q17. What is the difference between Dense Retrieval and Sparse Retrieval (e.g., BM25)?
**Answer:**
- **Sparse Retrieval (BM25)** relies on exact term frequencies and inverted keyword indices. It struggles with synonyms, paraphrasing, and cross-lingual queries (e.g., matching "sans lene me takleef" to "respiratory distress").
- **Dense Retrieval (E5 + FAISS)** projects text into a continuous semantic vector space where semantically related concepts are clustered close together regardless of exact vocabulary.

---

### Q18. What are the key architectural layers of the Streamlit dashboard?
**Answer:**
1. **Healthcare Assistant**: End-to-end chat interface with prompt suggestions, verified evidence badges, and latency metrics.
2. **Knowledge Base**: Overview of indexed documents, official URLs, vector counts, and PDF upload pipeline.
3. **RAG Pipeline Visualizer**: Step-by-step trace of query preprocessing, dense vector representations, raw similarity tables, and prompt construction.
4. **Chunking & Evaluation Lab**: Live benchmark tables, MRR bar charts, and an interactive chunk/overlap inspector.

---

### Q19. How did you verify citation correctness programmatically?
**Answer:**
In `scripts/evaluate.py` and `tests/test_citations.py`, citation correctness is evaluated by checking that every generated citation corresponds to a non-empty chunk, a valid indexed filename, a positive page number ($>0$), and a verified similarity score. In our automated evaluation, Citation Correctness was 100% across all configurations.

---

### Q20. What are the primary limitations and future scopes of this system?
**Answer:**
- **Limitations**: The system provides educational information only and cannot make clinical diagnoses; running large LLMs locally is hardware-dependent; the knowledge base requires periodic batch re-indexing.
- **Future Scope**: Integration of hybrid search (dense E5 + sparse BM25 via Reciprocal Rank Fusion), real-time API integration with the Central Pollution Control Board (CPCB) for live AQI alerts, and speech-to-text input for low-literacy urban slum populations.
