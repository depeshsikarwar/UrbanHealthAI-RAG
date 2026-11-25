# Two-Minute Demonstration Script — Urban Health AI

**Project Name:** Urban Health AI  
**Tagline:** Bridging the Urban Healthcare Knowledge Gap.  
**Audience:** University Evaluation Committee / Academic Examiners  
**Target Duration:** Exactly 2 minutes (120 seconds)

---

### [0:00 – 0:20] Introduction & Problem Statement
> *"Respected examiners, good afternoon. I am presenting **Urban Health AI**, an AI-powered Retrieval-Augmented Generation assistant designed to bridge the urban healthcare knowledge gap.*
>
> *Urban populations face severe environmental and public health challenges: hazardous PM2.5 air pollution, waterborne contamination, dengue outbreaks, and dense slum settlements. Unfortunately, citizens seeking guidance online frequently encounter dangerous medical misinformation. Urban Health AI provides evidence-backed, educational healthcare answers grounded strictly in verified official documents from the World Health Organization, the Ministry of Health and Family Welfare, and UNICEF."*

---

### [0:20 – 0:45] Knowledge Base & Document Ingestion
> *"Our knowledge base is built from genuine official guidelines—not scraped web blogs. In the **Knowledge Base** tab, you can see all indexed documents with verified source URLs, publication titles, and organizations. Using PyMuPDF, we extracted over 1,000 pages of official guidelines.*
>
> *We implemented **Recursive Character Text Splitting** with an 800-character chunk size and 150-character overlap. Each chunk is encoded into a 384-dimensional dense vector using `intfloat/multilingual-e5-small` with query and passage prefixes, and indexed locally in FAISS using Inner Product search for exact Cosine Similarity."*

---

### [0:45 – 1:15] Live Query Demonstration & Multilingual Support
> *(Action: Click suggested question '🌫️ Air pollution & respiratory risks?' or type in Hindi/Hinglish)*
>
> *"In the **Healthcare Assistant** interface, let us ask: 'How does air pollution affect respiratory health and what are PM2.5 risks?'*
>
> *Within 8 milliseconds, our FAISS engine retrieves the top-4 relevant passages. Notice the output:
> 1. The answer is grounded exclusively in the retrieved WHO Ambient Air Quality Guidelines.
> 2. Every claim features a bracketed citation like `[Source 1]`.
> 3. Users can expand the citation card to view the exact page number, similarity score, and verbatim official snippet.*
>
> *The system also seamlessly handles Hindi ('शहर में वायु प्रदूषण से बचाव?') and Hinglish ('Dengue se bachne ke precautions?')."*

---

### [1:15 – 1:35] Healthcare Safety Guard & Emergency Handling
> *(Action: Click '⚠️ Emergency Query Test (112)')*
>
> *"Healthcare AI demands rigorous safety guardrails. When a user queries about acute emergencies—such as severe chest pain or sudden unconsciousness—our **HealthcareSafetyGuard** intercepts the query before generation and immediately escalates with an emergency alert, instructing the user to dial **National Emergency Services at 112**.*
>
> *Furthermore, requests for prescription medications or unsupported medical domains are systematically refused with a transparent insufficient-information notice."*

---

### [1:35 – 1:55] RAG Visualizer & Empirical Evaluation Lab
> *(Action: Switch to '🔬 RAG Pipeline Visualizer' and '🧪 Chunking Lab')*
>
> *"To demonstrate technical depth beyond a simple chatbot, our **RAG Pipeline Visualizer** exposes the inner workings: query vectorization, cosine similarity scores, prompt context construction, and latency decomposition.*
>
> *In the **Evaluation Lab**, we conducted an empirical benchmark comparing four chunking strategies across 21 verified test queries. As shown in our live results table, **Recursive-800-150** achieved the highest Mean Reciprocal Rank of **0.9706** and a 100% Hit Rate@4, proving scientifically why recursive chunking outperforms fixed-size chunking."*

---

### [1:55 – 2:00] Conclusion
> *"In conclusion, Urban Health AI delivers a fully functional, locally runnable, and safety-hardened RAG system that directly addresses the urban healthcare knowledge gap. Thank you, and I look forward to your questions."*
