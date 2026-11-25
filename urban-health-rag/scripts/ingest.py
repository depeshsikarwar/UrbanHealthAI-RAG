import sys
import os
import json
import time

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, CHUNKING_CONFIGURATIONS
from src.document_loader import load_all_documents
from src.chunking import HealthcareChunker
from src.retrieval import FAISSVectorStore

def run_ingest(config_idx: int = 2):
    """
    Ingests official healthcare PDFs.
    Defaults to config_idx=2 (Recursive-800-150, the mandatory baseline).
    """
    cfg = CHUNKING_CONFIGURATIONS[config_idx]
    print(f"==================================================")
    print(f"Starting Ingestion with Configuration: {cfg['name']}")
    print(f"Chunk Size: {cfg['chunk_size']} | Overlap: {cfg['chunk_overlap']} | Method: {cfg['type']}")
    print(f"==================================================")
    
    start_t = time.time()
    
    # 1. Load documents
    print("1. Extracting text from official PDFs using PyMuPDF...")
    pages = load_all_documents()
    print(f"   -> Extracted {len(pages)} pages across all official healthcare documents.")
    
    if not pages:
        print("Error: No PDF documents found in data/documents. Run fetch script first.")
        return
        
    # 2. Chunk pages
    print(f"2. Splitting pages using {cfg['type']} chunker...")
    chunker = HealthcareChunker(
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["chunk_overlap"],
        method=cfg["type"]
    )
    chunks = chunker.split_pages(pages)
    print(f"   -> Generated {len(chunks)} text chunks.")
    
    # Show sample chunk
    if chunks:
        sample = chunks[0]
        print(f"\nSample Chunk Preview:")
        print(f"  - Document: {sample['title']} (p. {sample['page_number']})")
        print(f"  - Characters: {sample['char_count']}")
        print(f"  - Snippet: {sample['text'][:120]}...\n")
        
    # 3. Vector Embeddings & FAISS Index
    print("3. Generating multilingual-e5-small embeddings & building FAISS index...")
    index_name = f"index_{cfg['name']}"
    vectorstore = FAISSVectorStore(index_name=index_name)
    vectorstore.build_and_save(chunks)
    
    # Also save as default index if this is the default configuration
    if cfg["name"] == "Recursive-800-150":
        default_store = FAISSVectorStore(index_name="default_index")
        default_store.build_and_save(chunks)
        
    duration = time.time() - start_t
    print(f"Ingestion pipeline completed in {duration:.2f} seconds.")
    print("==================================================")

def ingest_all_configurations():
    """Builds separate FAISS indices for all 4 chunking configurations to enable actual retrieval experiments."""
    for idx in range(len(CHUNKING_CONFIGURATIONS)):
        run_ingest(idx)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        ingest_all_configurations()
    else:
        run_ingest(2) # Default baseline
