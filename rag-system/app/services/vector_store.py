# app/services/vector_store.py
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict
import numpy as np

class VectorStore:
    def __init__(self, persist_dir="data/chromadb"):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Free local embedding model (384 dim)
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Hot collection (recent docs, in-memory)
        self.hot_collection = self.client.get_or_create_collection(
            name="regulations_hot",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Cold collection (older docs)
        self.cold_collection = self.client.get_or_create_collection(
            name="regulations_cold",
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_chunks(self, chunks: List[Dict], batch_size: int = 100):
        """Batch insert with routing and parallel processing"""
        hot_chunks = [c for c in chunks if c['metadata'].get('is_recent')]
        cold_chunks = [c for c in chunks if not c['metadata'].get('is_recent')]
        
        print(f"Inserting {len(hot_chunks)} hot chunks and {len(cold_chunks)} cold chunks")
        
        # Process both collections in parallel
        with ThreadPoolExecutor(max_workers=2) as executor:
            hot_future = executor.submit(self._batch_insert_parallel, self.hot_collection, hot_chunks, batch_size)
            cold_future = executor.submit(self._batch_insert_parallel, self.cold_collection, cold_chunks, batch_size)
            
            hot_future.result()
            cold_future.result()
        
        print("All chunks inserted successfully!")
    
    def _batch_insert_parallel(self, collection, chunks: List[Dict], batch_size: int):
        """Insert chunks in batches with parallel embedding"""
        if not chunks:
            return
        
        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c['content'] for c in batch]
            
            # Generate embeddings
            embeddings = self.embedder.encode(texts, show_progress_bar=True).tolist()
            
            # Insert batch
            collection.add(
                documents=texts,
                embeddings=embeddings,
                metadatas=[c['metadata'] for c in batch],
                ids=[c['chunk_id'] for c in batch]
            )
            
            print(f"Inserted batch {i//batch_size + 1} ({len(batch)} chunks)")
    
    def search(self, query: str, collection_name: str = "hot", top_k: int = 50):
        """Search with automatic collection routing"""
        query_embedding = self.embedder.encode(query).tolist()
        
        collection = self.hot_collection if collection_name == "hot" else self.cold_collection
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        return results


# SINGLETON PATTERN - Ensures only ONE instance across the app
@lru_cache()
def get_vector_store():
    """Returns a singleton instance of VectorStore"""
    return VectorStore()