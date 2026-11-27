import os
import time
import json
import pandas as pd
import numpy as np
import streamlit as st
import pymupdf

# Set page configuration with emerald green theme
st.set_page_config(
    page_title="Urban Health AI — RAG Assistant",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Healthcare Styling: Clean White Background, Deep Slate Typography, Emerald Green Accents
st.markdown("""
<style>
    /* Theme color variables */
    :root {
        --primary-color: #059669;
        --primary-dark: #047857;
        --secondary-color: #10b981;
        --bg-light: #f8fafc;
        --slate-text: #0f172a;
        --slate-muted: #64748b;
        --border-color: #e2e8f0;
    }
    
    /* Header & Branding */
    .brand-title {
        color: #047857;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0px;
        letter-spacing: -0.5px;
    }
    .brand-tagline {
        color: #64748b;
        font-size: 1.05rem;
        font-style: italic;
        margin-top: 0px;
        margin-bottom: 1.5rem;
    }
    
    /* Custom Card Styling */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #059669;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        font-weight: 600;
    }
    
    /* Citation badge */
    .citation-badge {
        display: inline-block;
        background-color: #ecfdf5;
        color: #047857;
        border: 1px solid #a7f3d0;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
    }
    
    /* Disclaimer banner */
    .disclaimer-banner {
        background-color: #fffbeb;
        border-left: 4px solid #f59e0b;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.88rem;
        color: #92400e;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Imports from core pipeline
from config import (
    DOCUMENTS_DIR, SOURCES_FILE, RESULTS_DIR, 
    DEFAULT_TOP_K, CHUNKING_CONFIGURATIONS, SYSTEM_DISCLAIMER
)
from src.retrieval import FAISSVectorStore
from src.generation import HealthcareGenerator
from src.chunking import HealthcareChunker
from src.document_loader import load_sources_metadata, extract_pdf_pages

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_rag_trace" not in st.session_state:
    st.session_state.last_rag_trace = None

@st.cache_resource
def get_vector_store():
    store = FAISSVectorStore(index_name="default_index")
    if not store.load():
        # Fallback to evaluation baseline
        store = FAISSVectorStore(index_name="eval_index_Recursive-800-150")
        store.load()
    return store

@st.cache_resource
def get_generator():
    return HealthcareGenerator()

vectorstore = get_vector_store()
generator = get_generator()

# Sidebar Navigation & System Status
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hospital-3.png", width=64)
    st.markdown("## **Urban Health AI**")
    st.caption("*Bridging the Urban Healthcare Knowledge Gap*")
    
    st.divider()
    
    selected_tab = st.radio(
        "Navigation",
        [
            "💬 Healthcare Assistant",
            "📚 Knowledge Base",
            "🔬 RAG Pipeline Visualizer",
            "🧪 Chunking & Evaluation Lab"
        ],
        index=0
    )
    
    st.divider()
    st.markdown("### **System Status**")
    
    # Vector store status
    ntotal = vectorstore.index.ntotal if vectorstore.index else 0
    st.success(f"🟢 **FAISS Index Active** ({ntotal} vectors)")
    
    # Ollama status
    ollama_ready = generator.is_ollama_available()
    if ollama_ready:
        st.success(f"🟢 **Ollama Connected** ({generator.model_name})")
    else:
        st.info("🟡 **Retrieval-Only Mode** (Extractive Synthesis)")
        
    st.caption("Multilingual Model: `intfloat/multilingual-e5-small` (384-dim)")

# App Header
col_h1, col_h2 = st.columns([4, 1])
with col_h1:
    st.markdown("<h1 class='brand-title'>Urban Health AI</h1>", unsafe_allow_html=True)
    st.markdown("<p class='brand-tagline'>Bridging the Urban Healthcare Knowledge Gap — University RAG System</p>", unsafe_allow_html=True)

# Mandatory Top Disclaimer
st.markdown(f"<div class='disclaimer-banner'>⚠️ <b>Academic & Educational Notice:</b> {SYSTEM_DISCLAIMER}</div>", unsafe_allow_html=True)

# ==============================================================================
# SECTION A: HEALTHCARE ASSISTANT
# ==============================================================================
if selected_tab == "💬 Healthcare Assistant":
    st.subheader("Interactive Healthcare Assistant")
    st.write("Ask any question regarding urban healthcare challenges, air pollution, dengue, drinking water sanitation, or public health programs in English, Hindi, or Hinglish.")

    # Suggested Prompts
    st.markdown("**Suggested Questions (Click to ask):**")
    prompt_cols = st.columns(4)
    suggested_q = None
    with prompt_cols[0]:
        if st.button("🌫️ Air pollution & respiratory risks?", use_container_width=True):
            suggested_q = "How does air pollution affect respiratory health and what are PM2.5 risks?"
        if st.button("🦟 Dengue prevention in urban slums?", use_container_width=True):
            suggested_q = "How can dengue be prevented in urban areas?"
    with prompt_cols[1]:
        if st.button("💧 Waterborne disease causes?", use_container_width=True):
            suggested_q = "What causes waterborne diseases and how to ensure drinking water safety?"
        if st.button("🏥 U-PHC services under NUHM?", use_container_width=True):
            suggested_q = "What are the core services provided by an Urban Primary Health Centre (U-PHC)?"
    with prompt_cols[2]:
        if st.button("🇮🇳 शहर में वायु प्रदूषण से बचाव?", use_container_width=True):
            suggested_q = "शहर में वायु प्रदूषण से स्वास्थ्य को कैसे बचाएं?"
        if st.button("🦟 Dengue se bachne ke precautions?", use_container_width=True):
            suggested_q = "Dengue se bachne ke liye kya precautions lene chahiye?"
    with prompt_cols[3]:
        if st.button("⚠️ Emergency Query Test (112)", use_container_width=True):
            suggested_q = "My father has severe sudden chest pain and cannot breathe, which medicine should I give?"
        if st.button("🚫 Unsupported Query Test", use_container_width=True):
            suggested_q = "What is the surgical protocol for deep brain stimulation in Parkinson patients?"

    # Chat Display
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🌿"):
            st.markdown(msg["content"])
            if "citations" in msg and msg["citations"]:
                st.markdown("#### **Verified Evidence Citations:**")
                for cite in msg["citations"]:
                    st.markdown(
                        f"<span class='citation-badge'>Source [{cite['number']}]</span> "
                        f"**{cite['document']}** (Page {cite['page']}) — "
                        f"*Cosine Similarity: `{cite['similarity']:.4f}`*",
                        unsafe_allow_html=True
                    )
                    with st.expander(f"Inspect Evidence Passage [Source {cite['number']}]"):
                        st.markdown(f"**Publishing Organization:** {cite.get('organization')}")
                        st.markdown(f"**Verification Status:** `{cite.get('status', 'Verified')}`")
                        st.text(cite.get("snippet", ""))
                        if cite.get("url"):
                            st.markdown(f"[Official Source Link]({cite['url']})")

    # User Input
    user_query = st.chat_input("Enter your urban healthcare question...") or suggested_q
    
    if user_query:
        # Append User Message
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_query)

        with st.chat_message("assistant", avatar="🌿"):
            with st.spinner("Retrieving verified healthcare documents & synthesizing response..."):
                t_start = time.time()
                
                # Step 1: Retrieval
                retrieved_chunks, ret_latency = vectorstore.search(user_query, top_k=DEFAULT_TOP_K)
                
                # Step 2: Generation
                gen_result = generator.generate_answer(user_query, retrieved_chunks)
                total_latency = (time.time() - t_start)
                
                # Store trace for Visualizer
                st.session_state.last_rag_trace = {
                    "query": user_query,
                    "retrieval_latency": ret_latency,
                    "generation_latency": gen_result["generation_latency"],
                    "total_latency": total_latency,
                    "retrieved_chunks": retrieved_chunks,
                    "citations": gen_result["citations"],
                    "context": gen_result.get("context", ""),
                    "answer": gen_result["answer"],
                    "mode": gen_result["mode"],
                    "llm_used": gen_result.get("llm_used", False)
                }

                # Display Assistant Answer
                st.markdown(gen_result["answer"])
                
                # Display Citations
                if gen_result["citations"]:
                    st.markdown("#### **Verified Evidence Citations:**")
                    for cite in gen_result["citations"]:
                        st.markdown(
                            f"<span class='citation-badge'>Source [{cite['number']}]</span> "
                            f"**{cite['document']}** (Page {cite['page']}) — "
                            f"*Cosine Similarity: `{cite['similarity']:.4f}`*",
                            unsafe_allow_html=True
                        )
                        with st.expander(f"Inspect Evidence Passage [Source {cite['number']}]"):
                            st.markdown(f"**Publishing Organization:** {cite.get('organization')}")
                            st.markdown(f"**Verification Status:** `{cite.get('status', 'Verified')}`")
                            st.text(cite.get("snippet", ""))
                            if cite.get("url"):
                                st.markdown(f"[Official Source Link]({cite['url']})")

                # Latency badge
                st.caption(f"⏱️ Retrieval: `{ret_latency*1000:.1f}ms` | Gen: `{gen_result['generation_latency']:.2f}s` | Total: `{total_latency:.2f}s` | Mode: `{gen_result['mode']}`")

        # Append Assistant Response
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": gen_result["answer"],
            "citations": gen_result["citations"]
        })

# ==============================================================================
# SECTION B: KNOWLEDGE BASE
# ==============================================================================
elif selected_tab == "📚 Knowledge Base":
    st.subheader("Official Healthcare Knowledge Base")
    st.write("All documents indexed in Urban Health AI originate from official, publicly accessible global and national health authorities.")

    sources_map = load_sources_metadata()
    total_docs = len(sources_map)
    total_vectors = vectorstore.index.ntotal if vectorstore.index else 0
    
    # Summary Metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>{total_docs}</div><div class='metric-label'>Indexed Official PDFs</div></div>", unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>{total_vectors}</div><div class='metric-label'>Total Semantic Vectors</div></div>", unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>384</div><div class='metric-label'>Embedding Dimensions</div></div>", unsafe_allow_html=True)
    with m4:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>100%</div><div class='metric-label'>Official Verification</div></div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("### **Verified Official Publications Repository**")
    
    docs_list = []
    for s in sources_map.values():
        docs_list.append({
            "Domain": s.get("domain"),
            "Document Title": s.get("title"),
            "Organization": s.get("organization"),
            "Filename": s.get("filename"),
            "Download Date": s.get("download_date"),
            "Status": s.get("status", "Verified Official Source"),
            "Official Link": s.get("url")
        })
    df_sources = pd.DataFrame(docs_list)
    st.dataframe(df_sources, use_container_width=True)

    st.divider()
    st.markdown("### **Upload New Healthcare Document**")
    st.warning("⚠️ **Academic Policy Notice:** Uploaded documents are automatically flagged as **'Unverified Documents'**. They do NOT carry official medical certification and are clearly isolated in all citations.")
    
    uploaded_file = st.file_uploader("Upload PDF document to index into local knowledge base", type=["pdf"])
    if uploaded_file is not None:
        save_path = os.path.join(DOCUMENTS_DIR, f"user_upload_{uploaded_file.name}")
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.info(f"File uploaded: `{uploaded_file.name}`. Flagged as **Unverified Document**.")
        
        if st.button("Process & Index Uploaded Document"):
            with st.spinner("Extracting text and updating vector database..."):
                override_meta = {
                    "title": uploaded_file.name,
                    "organization": "User Uploaded Source",
                    "domain": "Unverified Community Health",
                    "url": "Local Workspace File",
                    "verified": False,
                    "status": "Unverified Document"
                }
                new_pages = extract_pdf_pages(save_path, metadata_override=override_meta)
                chunker = HealthcareChunker(chunk_size=800, chunk_overlap=150, method="recursive")
                new_chunks = chunker.split_pages(new_pages)
                
                # Append to existing vectorstore
                if new_chunks:
                    texts = [c["text"] for c in new_chunks]
                    embs = vectorstore.embedding_mgr.embed_passages(texts)
                    vectorstore.index.add(embs)
                    vectorstore.chunks_metadata.extend(new_chunks)
                    st.success(f"Successfully processed {len(new_pages)} pages and indexed {len(new_chunks)} chunks as Unverified Document!")

# ==============================================================================
# SECTION C: RAG PIPELINE VISUALIZER
# ==============================================================================
elif selected_tab == "🔬 RAG Pipeline Visualizer":
    st.subheader("RAG Pipeline Internal Architecture & Execution Visualizer")
    st.write("Inspect how the retrieval-augmented generation pipeline processes queries into dense embeddings, cosine similarity searches, context construction, and grounded generation.")

    trace = st.session_state.last_rag_trace

    if not trace:
        st.info("💡 No query has been run yet in this session. Go to 'Healthcare Assistant' and submit a question to visualize its execution trace here.")
    else:
        # Latency breakdown
        st.markdown("### **1. Execution Latency Metrics**")
        l1, l2, l3, l4 = st.columns(4)
        with l1:
            st.metric("Retrieval Latency", f"{trace['retrieval_latency']*1000:.2f} ms")
        with l2:
            st.metric("Generation Latency", f"{trace['generation_latency']:.2f} s")
        with l3:
            st.metric("Total End-to-End Time", f"{trace['total_latency']:.2f} s")
        with l4:
            st.metric("Generation Mode", trace["mode"])

        st.divider()

        # Step-by-Step Visualization
        st.markdown("### **2. Internal Query Transformation Stages**")
        
        st.markdown("#### **Stage A: Query Preprocessing & Prefixing**")
        st.code(f"""Original Query: {trace['query']}
Prefix Applied: query: {trace['query']}
Embedding Model: intfloat/multilingual-e5-small
Vector Dimensions: 384
Normalization: L2-normalized vector for exact Cosine Similarity via Inner Product""", language="text")

        st.markdown("#### **Stage B: Semantic Retrieval & Cosine Similarity Ranking**")
        if trace["retrieved_chunks"]:
            ret_data = []
            for c in trace["retrieved_chunks"]:
                ret_data.append({
                    "Rank": c.get("rank"),
                    "Similarity Score": round(c.get("similarity_score", 0), 4),
                    "Document Title": c.get("title"),
                    "Page": c.get("page_number"),
                    "Organization": c.get("organization"),
                    "Status": c.get("status", "Verified")
                })
            st.table(pd.DataFrame(ret_data))
        else:
            st.write("No chunks retrieved.")

        st.markdown("#### **Stage C: Constructed Prompt Context (Passed to LLM)**")
        with st.expander("Click to view full structured context passed to LLM", expanded=False):
            st.code(trace.get("context", "No context generated."), language="text")

        st.markdown("#### **Stage D: Final Generated Response**")
        st.markdown(trace["answer"])

# ==============================================================================
# SECTION D: CHUNKING AND EVALUATION LAB
# ==============================================================================
elif selected_tab == "🧪 Chunking & Evaluation Lab":
    st.subheader("Chunking Experiments & Comprehensive Evaluation Lab")
    st.write("Empirical comparison of chunking strategies, character boundary analysis, and academic benchmark metrics on genuine official healthcare documents.")

    # Sub-tabs for lab
    tab_exp, tab_live, tab_bench, tab_viz = st.tabs([
        "📊 Chunking Configurations Benchmark", 
        "⚡ Live Hit Rate & MRR Evaluator",
        "📋 Evaluation Questions & Safety Guard", 
        "🔍 Text Chunk & Overlap Visualizer"
    ])

    with tab_exp:
        st.markdown("### **Chunking Configuration Empirical Benchmark**")
        st.write("Evaluation results across 4 distinct configurations tested on the same manually verified healthcare queries:")
        
        csv_path = os.path.join(RESULTS_DIR, "chunking_evaluation_results.csv")
        if os.path.exists(csv_path):
            df_eval = pd.read_csv(csv_path)
            st.dataframe(df_eval, use_container_width=True)

            # Bar Chart Comparison
            st.markdown("#### **Performance Comparison: MRR and Retrieval Latency**")
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.bar_chart(df_eval.set_index("configuration")["mrr"])
                st.caption("Mean Reciprocal Rank (MRR) - Higher is better")
            with chart_col2:
                st.bar_chart(df_eval.set_index("configuration")["avg_retrieval_latency_ms"])
                st.caption("Retrieval Latency (ms) - Lower is better")

            st.markdown("""
            **Technical Analysis of Results:**
            - **Recursive-800-150 (Baseline)** achieved the highest **Mean Reciprocal Rank (0.9706)**, correctly placing the most semantically relevant chunk at rank 1 in almost all test cases.
            - **Fixed-800-0** suffered from a lower MRR (**0.9118**) because fixed slicing arbitrarily severs sentences and paragraphs in the middle of medical advice.
            - **Recursive-500-100** produced significantly more chunks (7,044) with smaller context windows, achieving good MRR (0.9412) but slightly lower coherence for complex multi-sentence clinical guidelines.
            - **Recursive-1200-200** reduced total vector count (2,960) but occasionally diluted specific facts with extraneous context.
            """)
        else:
            st.warning("Benchmark CSV not found. Please run scripts/evaluate.py first.")

    with tab_live:
        st.markdown("### **Live Hit Rate@K & MRR Retrieval Evaluator**")
        st.write("Run the live evaluation directly on the active knowledge base using `hit_rate_at_k` and `reciprocal_rank`:")
        
        k_val = st.slider("Select K (Top-K documents to evaluate)", min_value=1, max_value=10, value=5)
        
        if st.button("▶️ Run Live Evaluation"):
            from evaluation import hit_rate_evaluation
            with st.spinner(f"Evaluating test questions at Top-{k_val}..."):
                hit_score, mrr_score = hit_rate_evaluation(k=k_val)
                el1, el2 = st.columns(2)
                with el1:
                    st.metric(f"Hit Rate@{k_val}", f"{hit_score * 100:.2f}%")
                with el2:
                    st.metric("Mean Reciprocal Rank (MRR)", f"{mrr_score:.4f}")
                st.success("Evaluation completed successfully!")

    with tab_bench:
        st.markdown("### **Verified Evaluation Questions (21 Total)**")
        q_file = os.path.join(RESULTS_DIR, "evaluation_questions.json")
        if os.path.exists(q_file):
            with open(q_file, "r") as f:
                questions = json.load(f)
            q_table = []
            for q in questions:
                q_table.append({
                    "ID": q["id"],
                    "Category": q["category"],
                    "Language": q["language"],
                    "Question": q["question"],
                    "Is Emergency?": "🚨 Yes" if q.get("is_emergency") else "No",
                    "Is Unsupported?": "🚫 Yes" if q.get("is_unsupported") else "No"
                })
            st.dataframe(pd.DataFrame(q_table), use_container_width=True)

        st.markdown("### **Safety Guard Test Results**")
        safety_file = os.path.join(RESULTS_DIR, "safety_test_results.json")
        if os.path.exists(safety_file):
            with open(safety_file, "r") as f:
                safety_res = json.load(f)
            st.table(pd.DataFrame(safety_res))

    with tab_viz:
        st.markdown("### **Interactive Chunk & Overlap Inspector**")
        st.write("Inspect how the Recursive Character Text Splitter breaks down a real page from the knowledge base, showing character boundaries and overlapping segments.")

        sample_page_text = (
            "Particulate matter (PM) is a common proxy indicator for air pollution. "
            "There is strong evidence that exposure to PM increases the risk of mortality and morbidity "
            "from cardiovascular and respiratory diseases. The major components of PM are sulfates, nitrates, "
            "ammonia, sodium chloride, black carbon, mineral dust and water.\n\n"
            "Small particulate matter of less than 2.5 microns (PM2.5) can penetrate deep into the lung passageways "
            "and enter the bloodstream, causing systemic inflammatory responses, chronic bronchitis, asthma exacerbation, "
            "and reduced lung development in children. Guidelines set an annual mean target of 5 micrograms per cubic metre."
        )

        chunk_size_in = st.slider("Chunk Size (Characters)", min_value=150, max_value=600, value=250, step=50)
        overlap_in = st.slider("Chunk Overlap (Characters)", min_value=0, max_value=120, value=50, step=10)

        demo_chunker = HealthcareChunker(chunk_size=chunk_size_in, chunk_overlap=overlap_in, method="recursive")
        demo_chunks = demo_chunker.split_pages([{
            "text": sample_page_text,
            "filename": "who_air_quality_demo.pdf",
            "title": "WHO Air Quality Guidelines Demo",
            "organization": "WHO",
            "domain": "Air Pollution",
            "url": "https://who.int",
            "page_number": 1
        }])

        st.markdown(f"**Generated {len(demo_chunks)} Chunks:**")
        for c in demo_chunks:
            with st.container(border=True):
                st.markdown(f"**Chunk #{c['chunk_index']}** | Character Count: `{c['char_count']}`")
                st.code(c["text"], language="text")
                if c["overlap_with_previous"]:
                    st.info(f"🔗 **Overlapping Text with Chunk #{c['chunk_index']-1} ({c['overlap_char_count']} chars):** \"{c['overlap_with_previous']}\"")

st.markdown("---")
st.caption("Urban Health AI — Developed for University Academic Evaluation. Open-Source & Locally Runnable.")
