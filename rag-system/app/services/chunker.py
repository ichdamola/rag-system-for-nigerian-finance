# app/services/chunker.py
from langchain_text_splitters import RecursiveCharacterTextSplitter
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict
import re

class SmartChunker:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,          # ~150 tokens
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len
        )
    
    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """Chunk documents in parallel"""
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(self._chunk_single_doc, doc) for doc in documents]
            all_chunks = []
            for future in futures:
                chunks = future.result()
                all_chunks.extend(chunks)
        
        print(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks
    
    def _chunk_single_doc(self, doc: Dict) -> List[Dict]:
        """Chunk a single document"""
        chunks = []
        splits = self.splitter.split_text(doc['content'])
        
        for i, chunk in enumerate(splits):
            chunks.append({
                'content': chunk,
                'chunk_id': f"{doc['source']}_chunk_{i}",
                'source': doc['source'],
                'metadata': self.extract_metadata(doc, chunk, i)
            })
        return chunks
    
    def extract_metadata(self, doc: Dict, chunk: str, chunk_index: int) -> Dict:
        """Extract year, source type, section"""
        year_match = re.search(r'20\d{2}', doc['source'])
        
        return {
            'year': int(year_match.group()) if year_match else None,
            'is_recent': year_match and int(year_match.group()) >= 2023,
            'doc_type': self.classify_document(doc['source']),
            'chunk_index': chunk_index,
            'file_type': doc.get('file_type', 'unknown')
        }
    
    def classify_document(self, filename: str) -> str:
        """Classify document by regulatory body"""
        filename_lower = filename.lower()
        if 'cbn' in filename_lower: return 'CBN'
        if 'naicom' in filename_lower: return 'NAICOM'
        if 'firs' in filename_lower: return 'FIRS'
        if 'sec' in filename_lower: return 'SEC'
        return 'OTHER'