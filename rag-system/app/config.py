# app/config.py
import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv()

class Config:
    """Base configuration"""
    # API Keys
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')
    
    # Database paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    VECTOR_DB_PATH = str(DATA_DIR / "chroma_db")
    CACHE_DB_PATH = str(DATA_DIR / "cache.db")
    SEMANTIC_CACHE_PATH = str(DATA_DIR / "semantic_cache")
    
    # LLM settings
    LLM_MODEL = os.getenv('LLM_MODEL', 'llama-3.1-8b-instant')
    LLM_TEMPERATURE = float(os.getenv('LLM_TEMPERATURE', '0.1'))
    LLM_MAX_TOKENS = int(os.getenv('LLM_MAX_TOKENS', '1024'))
    
    # RAG settings
    TOP_K_RETRIEVAL = int(os.getenv('TOP_K_RETRIEVAL', '8'))
    RERANK_TOP_K = int(os.getenv('RERANK_TOP_K', '12'))
    
    # Cache settings
    CACHE_TTL_HOURS = int(os.getenv('CACHE_TTL_HOURS', '24'))
    SEMANTIC_SIMILARITY_THRESHOLD = float(os.getenv('SEMANTIC_SIMILARITY_THRESHOLD', '0.1'))
    
    # Server settings
    HOST = os.getenv('HOST', '0.0.0.0')
    PORT = int(os.getenv('PORT', '8000'))
    WORKERS = int(os.getenv('WORKERS', '1'))
    
    # CORS
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', '*').split(',')
    
    # Environment
    ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    
    @classmethod
    def validate(cls):
        """Validate required configuration"""
        errors = []
        
        if not cls.GROQ_API_KEY:
            errors.append("GROQ_API_KEY is required")
        
        if not cls.DATA_DIR.exists():
            cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        if errors:
            raise ValueError(f"Configuration errors: {', '.join(errors)}")
        
        return True
    
    @classmethod
    def display(cls):
        """Display current configuration (safe - no secrets)"""
        return {
            "environment": cls.ENVIRONMENT,
            "debug": cls.DEBUG,
            "llm_model": cls.LLM_MODEL,
            "top_k": cls.TOP_K_RETRIEVAL,
            "cache_ttl_hours": cls.CACHE_TTL_HOURS,
            "host": cls.HOST,
            "port": cls.PORT,
            "data_dir": str(cls.DATA_DIR),
            "api_key_set": bool(cls.GROQ_API_KEY)
        }


class DevelopmentConfig(Config):
    """Development-specific configuration"""
    DEBUG = True
    WORKERS = 1


class ProductionConfig(Config):
    """Production-specific configuration"""
    DEBUG = False
    WORKERS = 4
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', 'https://yourdomain.com').split(',')
    
    @classmethod
    def validate(cls):
        """Additional production validations"""
        super().validate()
        
        if cls.CORS_ORIGINS == ['*']:
            raise ValueError("Production must specify explicit CORS_ORIGINS")
        
        return True


class TestConfig(Config):
    """Test-specific configuration"""
    DEBUG = True
    CACHE_DB_PATH = ":memory:"  # In-memory for tests
    ENVIRONMENT = "test"


# Factory function to get the right config
def get_config():
    """Get configuration based on environment"""
    env = os.getenv('ENVIRONMENT', 'development').lower()
    
    config_map = {
        'development': DevelopmentConfig,
        'production': ProductionConfig,
        'test': TestConfig
    }
    
    config_class = config_map.get(env, DevelopmentConfig)
    config_class.validate()
    
    return config_class