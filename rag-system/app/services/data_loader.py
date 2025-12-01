# app/services/data_loader.py
from unstructured.partition.auto import partition
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict

class DocumentLoader:
    def __init__(self, data_dir="data/raw"):
        self.data_dir = Path(data_dir)
    
    def load_documents(self) -> List[Dict]:
        """Load PDFs, DOCX, HTML from data/raw in parallel"""
        files = [f for f in self.data_dir.glob("**/*") 
                if f.suffix in ['.pdf', '.docx', '.html', '.txt']]
        
        # Process documents in parallel (4 workers)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(self._process_file, file) for file in files]
            docs = [future.result() for future in futures if future.result()]
        
        return docs
    
    def _process_file(self, file: Path) -> Dict:
        """Process a single file"""
        try:
            elements = partition(str(file))
            text = "\n".join([e.text for e in elements])
            return {
                'content': self.clean_text(text),
                'source': file.name,
                'path': str(file),
                'file_type': file.suffix
            }
        except Exception as e:
            print(f"Error processing {file.name}: {e}")
            return None
    
    def clean_text(self, text: str) -> str:
        """Remove headers, footers, page numbers"""
        text = re.sub(r'Page \d+( of \d+)?', '', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'^\s*[\r\n]', '', text, flags=re.MULTILINE)
        return text.strip()