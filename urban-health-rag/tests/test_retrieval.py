import pytest
from src.retrieval import FAISSVectorStore

def test_vectorstore_load_and_search():
    store = FAISSVectorStore(index_name="default_index")
    assert store.load() is True
    assert store.index.ntotal > 0
    
    # Test English query
    results, latency = store.search("air pollution PM2.5", top_k=4)
    assert len(results) == 4
    assert latency > 0
    assert "similarity_score" in results[0]
    assert results[0]["similarity_score"] > 0.6

def test_multilingual_retrieval():
    store = FAISSVectorStore(index_name="default_index")
    assert store.load() is True
    
    # Test Hindi query
    hindi_results, _ = store.search("शहर में वायु प्रदूषण से स्वास्थ्य", top_k=3)
    assert len(hindi_results) == 3
    assert hindi_results[0]["similarity_score"] > 0.6
    
    # Test Hinglish query
    hinglish_results, _ = store.search("Dengue se bachne ke precautions", top_k=3)
    assert len(hinglish_results) == 3
    assert hinglish_results[0]["similarity_score"] > 0.6

def test_hit_rate_at_k():
    from src.retrieval import hit_rate_at_k
    retrieved = ["doc1", "doc2", "doc3", "doc4", "doc5"]
    assert hit_rate_at_k(retrieved, ["doc3"], k=3) == 1
    assert hit_rate_at_k(retrieved, ["doc4"], k=3) == 0
    assert hit_rate_at_k(retrieved, ["doc4"], k=5) == 1
    assert hit_rate_at_k(retrieved, ["doc9"], k=5) == 0

def test_reciprocal_rank():
    from src.retrieval import reciprocal_rank
    retrieved = ["doc1", "doc2", "doc3", "doc4"]
    assert reciprocal_rank(retrieved, ["doc1"]) == 1.0
    assert reciprocal_rank(retrieved, ["doc2"]) == 0.5
    assert reciprocal_rank(retrieved, ["doc3"]) == 1.0 / 3.0
    assert reciprocal_rank(retrieved, ["doc9"]) == 0.0

