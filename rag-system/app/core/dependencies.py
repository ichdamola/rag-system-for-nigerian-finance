# app/core/dependencies.py
from functools import lru_cache
from app.services.vector_store import VectorStore
from app.services.cache import CacheSystem
from app.services.llm import LLMService

@lru_cache()
def get_vector_store():
    """Singleton VectorStore instance - loaded once, reused everywhere"""
    return VectorStore()

@lru_cache()
def get_cache_system():
    """Singleton CacheSystem instance"""
    return CacheSystem()

@lru_cache()
def get_llm_service():
    """Singleton LLMService instance"""
    return LLMService()