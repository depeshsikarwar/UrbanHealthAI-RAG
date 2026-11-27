import os
import sys
import json
from typing import List, Dict, Any

# Ensure project root is in Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.retrieval import FAISSVectorStore, hit_rate_at_k, reciprocal_rank

# Default evaluation dataset tailored to Urban Health AI knowledge base
DEFAULT_HEALTHCARE_TEST_DATASET = [
    {
        "question": "What are the health risks associated with ambient particulate matter (PM2.5 and PM10) exposure?",
        "relevant_text": "particulate matter"
    },
    {
        "question": "How can dengue be prevented in urban areas?",
        "relevant_text": "dengue"
    },
    {
        "question": "What causes waterborne diseases and how to ensure drinking water safety?",
        "relevant_text": "water"
    },
    {
        "question": "What are the core services provided by an Urban Primary Health Centre (U-PHC)?",
        "relevant_text": "primary health"
    },
    {
        "question": "How does air pollution affect respiratory health and asthma?",
        "relevant_text": "respiratory"
    }
]


def load_test_dataset() -> List[Dict[str, Any]]:
    """Loads benchmark evaluation questions if available, else uses default dataset."""
    questions_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "evaluation_questions.json")
    if os.path.exists(questions_file):
        try:
            with open(questions_file, "r", encoding="utf-8") as f:
                raw_qs = json.load(f)
            # Use non-unsupported, non-emergency questions
            dataset = []
            for q in raw_qs:
                if not q.get("is_unsupported") and not q.get("is_emergency") and q.get("expected_keywords"):
                    dataset.append({
                        "question": q["question"],
                        "relevant_text": q["expected_keywords"][0]
                    })
            if dataset:
                return dataset
        except Exception:
            pass
    return DEFAULT_HEALTHCARE_TEST_DATASET


def hit_rate_evaluation(dataset: List[Dict[str, str]] = None, k: int = 5):
    """
    Evaluates retrieval performance using Hit Rate@K and Mean Reciprocal Rank (MRR)
    against the indexed Urban Health AI vector database.
    """
    if dataset is None:
        dataset = load_test_dataset()

    if not dataset:
        print("Test dataset is empty.")
        return 0.0, 0.0

    print("Loading Urban Health FAISS Vector Store...")
    vectorstore = FAISSVectorStore(index_name="default_index")
    if not vectorstore.load():
        # Fallback to evaluation baseline index if default_index is not loaded
        vectorstore = FAISSVectorStore(index_name="eval_index_Recursive-800-150")
        vectorstore.load()

    hits = 0
    rr_scores = []

    print(f"\nEvaluating {len(dataset)} questions with Top-{k} retrieval...\n")

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        relevant_text = item["relevant_text"].casefold()

        # Retrieve top-K chunks using FAISS cosine similarity
        results, latency = vectorstore.search(question, top_k=k)

        # Check if relevant phrase appears in any retrieved chunk
        matching_ranks = []
        for rank, res in enumerate(results, start=1):
            chunk_text = res.get("text", "").casefold()
            if relevant_text in chunk_text:
                matching_ranks.append(rank)

        is_hit = 1 if len(matching_ranks) > 0 else 0
        hits += is_hit

        # Calculate Reciprocal Rank for this question
        rr = (1.0 / matching_ranks[0]) if matching_ranks else 0.0
        rr_scores.append(rr)

        first_doc = results[0]["title"] if results else "None"
        page = results[0].get("page_number", "?") if results else "?"

        print(f"[{idx}/{len(dataset)}] Q: {question}")
        print(f"   -> Top Match: {first_doc} (p. {page})")
        print(f"   -> Keyword '{relevant_text}' found: {'YES (Hit)' if is_hit else 'NO'} | RR: {rr:.4f} | Latency: {latency * 1000:.2f}ms\n")

    hit_rate = hits / len(dataset)
    mrr = sum(rr_scores) / len(dataset) if rr_scores else 0.0

    print("========== RETRIEVAL EVALUATION RESULTS ==========")
    print(f"Total Questions Evaluated: {len(dataset)}")
    print(f"Successful Hits: {hits}")
    print(f"Hit Rate@{k}: {hit_rate:.4f} ({hit_rate * 100:.2f}%)")
    print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
    print("==================================================")

    return hit_rate, mrr


if __name__ == "__main__":
    hit_rate_evaluation(k=5)
