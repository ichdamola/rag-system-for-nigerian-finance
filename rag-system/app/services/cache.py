# app/services/cache.py
import chromadb
import sqlite3
import hashlib
from datetime import datetime, timedelta

class CacheSystem:
    def __init__(self):
        # L1: In-memory (fastest)
        self.memory_cache = {}
        
        # L2: SQLite (persistent)
        self.db = sqlite3.connect('data/cache.db', check_same_thread=False)
        self._init_db()
        
        # L3: Semantic cache in ChromaDB
        self.semantic_cache = chromadb.PersistentClient(
            path="data/semantic_cache"
        ).get_or_create_collection("query_cache")
        print("HELLO FROM MAINPY3")
    
    def _init_db(self):
        self.db.execute('''
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT,
                timestamp REAL
            )
        ''')
    
    def get(self, query):
        # L1: Check memory
        cache_key = hashlib.md5(query.lower().encode()).hexdigest()
        if cache_key in self.memory_cache:
            return self.memory_cache[cache_key]
        
        # L2: Check SQLite
        cursor = self.db.execute(
            'SELECT value FROM cache WHERE key=? AND timestamp>?',
            (cache_key, (datetime.now() - timedelta(hours=24)).timestamp())
        )
        row = cursor.fetchone()
        if row:
            self.memory_cache[cache_key] = row[0]  # Promote to L1
            return row[0]
        
        # L3: Semantic similarity search
        results = self.semantic_cache.query(
            query_texts=[query],
            n_results=1
        )
        # Extract distances safely
        distances_list = results.get("distances", [])

        # Check if we have at least one distance value
        if distances_list and len(distances_list[0]) > 0:
            distance = distances_list[0][0]

            if distance < 0.1:
                return results["documents"][0][0]
        
        return None
    
    # def set(self, query, response):
    #     # Don't cache empty responses
    #     if not response or (isinstance(response, (list, str)) and not response):
    #         return
            
    #     cache_key = hashlib.md5(query.lower().encode()).hexdigest()
    #     self.memory_cache[cache_key] = response
    #     self.db.execute(
    #         'INSERT OR REPLACE INTO cache VALUES (?, ?, ?)',
    #         (cache_key, response, datetime.now().timestamp())
    #     )
    #     self.db.commit()

    def set(self, query, response):
        """Store response in cache"""
        # Convert response to string if needed
        if isinstance(response, (list, dict)):
            import json
            response_str = json.dumps(response)
        else:
            response_str = str(response)
        
        # Don't cache empty responses
        if not response_str or response_str.strip() in ['', '[]', '{}', 'None']:
            print(f"⚠ Skipping cache for empty response")
            return
        
        print(f"✓ Caching response")
        cache_key = hashlib.md5(query.lower().encode()).hexdigest()
        
        # Store in L1 (memory) - store original format
        self.memory_cache[cache_key] = response
        
        # Store in L2 (SQLite) - store as string
        self.db.execute(
            'INSERT OR REPLACE INTO cache VALUES (?, ?, ?)',
            (cache_key, response_str, datetime.now().timestamp())
        )
        self.db.commit()