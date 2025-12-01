# app/scripts/populate_db.py
from app.services.data_loader import DocumentLoader
from app.services.chunker import SmartChunker
from app.core.dependencies import get_vector_store
import time

def main():
    print("=" * 50)
    print("Starting Vector Database Population")
    print("=" * 50)
    
    start_time = time.time()
    
    # Step 1: Load documents
    print("\n[1/3] Loading documents...")
    loader = DocumentLoader()
    docs = loader.load_documents()
    print(f"✓ Loaded {len(docs)} documents")
    
    # Step 2: Chunk documents
    print("\n[2/3] Chunking documents (parallel)...")
    chunker = SmartChunker()
    chunks = chunker.chunk_documents(docs)
    print(f"✓ Created {len(chunks)} chunks")
    
    # Step 3: Insert into vector DB
    print("\n[3/3] Inserting into ChromaDB (parallel)...")
    vector_store = get_vector_store()
    vector_store.add_chunks(chunks, batch_size=100)
    
    elapsed = time.time() - start_time
    print(f"\n✓ Complete! Total time: {elapsed:.2f}s")
    print(f"✓ Average: {len(chunks)/elapsed:.0f} chunks/second")

if __name__ == "__main__":
    main()