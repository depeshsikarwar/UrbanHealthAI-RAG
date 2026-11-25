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
