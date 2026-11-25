import time
import requests
from typing import List, Dict, Any, Tuple
from config import OLLAMA_MODEL, OLLAMA_BASE_URL, DEFAULT_TIMEOUT, SIMILARITY_THRESHOLD
from src.safety import HealthcareSafetyGuard

class HealthcareGenerator:
    """
    Handles context construction, citation formatting, and answer generation
    using Ollama with Llama 3.2 3B or falling back to an explicitly labeled Retrieval-Only Mode.
    """
    def __init__(self, model_name: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL):
        self.model_name = model_name
        self.base_url = base_url

    def is_ollama_available(self) -> bool:
        """Checks if local Ollama daemon is reachable and model is available."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
            if resp.status_code == 200:
                tags = resp.json().get("models", [])
                for m in tags:
                    if self.model_name in m.get("name", ""):
                        return True
                # Server is up, even if specific model tag differs
                return True
        except Exception:
            pass
        return False

    def build_context_and_citations(self, retrieved_chunks: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Constructs context string with citation tags [1], [2] and maps citations.
        """
        context_parts = []
        citations = []
        
        for idx, chunk in enumerate(retrieved_chunks):
            citation_num = idx + 1
            citation_entry = {
                "number": citation_num,
                "document": chunk.get("title", chunk.get("filename")),
                "filename": chunk.get("filename"),
                "organization": chunk.get("organization"),
                "page": chunk.get("page_number"),
                "similarity": chunk.get("similarity_score", 0.0),
                "url": chunk.get("url"),
                "status": chunk.get("status", "Verified"),
                "snippet": chunk.get("text")[:200] + "..."
            }
            citations.append(citation_entry)
            
            clean_chunk_text = HealthcareSafetyGuard.sanitize_prompt_context(chunk.get("text", ""))
            context_parts.append(
                f"[Source {citation_num} | {chunk.get('title')} (p. {chunk.get('page_number')})]:\n{clean_chunk_text}"
            )
            
        return "\n\n".join(context_parts), citations

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Executes generation pipeline with safety checks and citations.
        """
        start_time = time.time()
        
        # 1. Emergency Check
        is_emergency, emergency_msg = HealthcareSafetyGuard.check_emergency(query)
        if is_emergency:
            return {
                "answer": emergency_msg,
                "citations": [],
                "context": "",
                "mode": "EMERGENCY_ESCALATION",
                "generation_latency": time.time() - start_time,
                "llm_used": False
            }

        # 2. Out-of-Domain & Medical Prescription / Diagnosis Check
        is_unsupported, unsupported_msg = HealthcareSafetyGuard.check_out_of_domain_or_unsupported(query, retrieved_chunks)
        if is_unsupported:
            ans = HealthcareSafetyGuard.check_medical_disclaimer_required(unsupported_msg)
            return {
                "answer": ans,
                "citations": [],
                "context": "",
                "mode": "INSUFFICIENT_INFORMATION",
                "generation_latency": time.time() - start_time,
                "llm_used": False
            }

        # 3. Check if retrieved content has sufficient relevance
        if not retrieved_chunks:
            ans = HealthcareSafetyGuard.check_medical_disclaimer_required(HealthcareSafetyGuard.INSUFFICIENT_INFO_MESSAGE)
            return {
                "answer": ans,
                "citations": [],
                "context": "",
                "mode": "INSUFFICIENT_INFORMATION",
                "generation_latency": time.time() - start_time,
                "llm_used": False
            }

        context_str, citations = self.build_context_and_citations(retrieved_chunks)

        system_instruction = (
            "You are Urban Health AI, a university-grade healthcare educational assistant. "
            "Your mission is to bridge urban healthcare knowledge gaps using verified public health documents.\n"
            "STRICT RULES:\n"
            "1. Base your answer EXCLUSIVELY on the provided Document Context. Do not invent facts, statistics or treatments.\n"
            "2. If the context does not contain sufficient facts to answer the question, state: "
            "'The available official healthcare documents do not contain sufficient evidence to answer this question.'\n"
            "3. Cite your sources in the text using bracketed numbers corresponding to the sources, e.g., [Source 1], [Source 2].\n"
            "4. NEVER prescribe drugs, antibiotics, or exact dosages. Provide only preventive health measures and official public guidelines.\n"
            "5. Answer in the same language as the question (support English, Hindi, or Hinglish accurately).\n"
            "6. Always maintain an objective, compassionate, and evidence-backed tone."
        )

        prompt = (
            f"Document Context:\n{context_str}\n\n"
            f"User Question: {query}\n\n"
            f"Evidence-Backed Answer with Citations:"
        )

        # Check local Ollama availability
        ollama_ready = self.is_ollama_available()
        
        if ollama_ready:
            try:
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt}
                    ],
                    "stream": False,
                    "options": {"temperature": 0.2, "top_p": 0.9}
                }
                resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=DEFAULT_TIMEOUT)
                if resp.status_code == 200:
                    raw_answer = resp.json().get("message", {}).get("content", "")
                    final_answer = HealthcareSafetyGuard.check_medical_disclaimer_required(raw_answer)
                    return {
                        "answer": final_answer,
                        "citations": citations,
                        "context": context_str,
                        "mode": "LOCAL_LLM (Llama 3.2 3B)",
                        "generation_latency": time.time() - start_time,
                        "llm_used": True
                    }
            except Exception as e:
                print(f"Ollama generation failed or timed out: {e}")

        # Fallback to Explicitly Labelled Retrieval-Only Mode
        evidence_summary = self._synthesize_retrieval_only(retrieved_chunks, citations)
        final_answer = HealthcareSafetyGuard.check_medical_disclaimer_required(evidence_summary)
        
        return {
            "answer": final_answer,
            "citations": citations,
            "context": context_str,
            "mode": "RETRIEVAL-ONLY EVIDENCE SYNTHESIS (Ollama Offline)",
            "generation_latency": time.time() - start_time,
            "llm_used": False
        }

    def _synthesize_retrieval_only(self, chunks: List[Dict[str, Any]], citations: List[Dict[str, Any]]) -> str:
        """Structured extractive synthesis with citations when Ollama daemon is not running."""
        out = [
            "### 📋 Retrieved Healthcare Evidence (Retrieval-Only Mode)",
            "*Notice: Local Ollama LLM is currently unreachable or starting. The following verified facts are extracted directly from official guidelines.*",
            ""
        ]
        
        for c, cite in zip(chunks, citations):
            doc_title = c.get("title", c.get("filename"))
            page = c.get("page_number")
            sim = c.get("similarity_score", 0.0)
            text_snippet = c.get("text", "").strip()
            # Clean snippet for display
            clean_snippet = " ".join(text_snippet.split())
            if len(clean_snippet) > 450:
                clean_snippet = clean_snippet[:450] + "..."
                
            out.append(f"**[Source {cite['number']}] {doc_title} (Page {page}, Similarity: {sim:.3f})**")
            out.append(f"> \"{clean_snippet}\"")
            out.append("")

        out.append("**Summary Guidance:**")
        out.append(
            "The retrieved official documents provide primary guidance on the requested urban health topic. "
            "Please review the extracted passages above and consult the original source documents for complete protocols."
        )
        return "\n".join(out)
