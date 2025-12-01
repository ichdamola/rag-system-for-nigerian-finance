# app/main.py
from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.core.dependencies import get_vector_store, get_cache_system, get_llm_service
from app.services.retriever import HybridRetriever
from app.config import get_config
from prometheus_client import Counter, Histogram, generate_latest
import time

config = get_config()

app = FastAPI(
    title="Nigerian Finance RAG API",
    description="Production-grade RAG system for Nigerian financial regulations",
    version="1.0.0",
    debug=config.DEBUG
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics
REQUEST_COUNT = Counter('rag_requests_total', 'Total requests')
REQUEST_LATENCY = Histogram('rag_request_duration_seconds', 'Request latency')
CACHE_HITS = Counter('cache_hits_total', 'Cache hits', ['layer'])

class QueryRequest(BaseModel):
    query: str
    stream: bool = True
    top_k: int = config.TOP_K_RETRIEVAL

@app.post("/query")
async def query_endpoint(
    req: QueryRequest,
    vector_store = Depends(get_vector_store),
    cache = Depends(get_cache_system),
    llm = Depends(get_llm_service)
):
    """Query the RAG system with caching and streaming support"""
    REQUEST_COUNT.inc()
    start = time.time()
    
    try:
        # Check cache first
        cached_response = cache.get(req.query)
        if cached_response:
            CACHE_HITS.labels(layer='L1_or_L2').inc()
            REQUEST_LATENCY.observe(time.time() - start)
            return {"response": cached_response, "cached": True}
        
        # Retrieve context
        retriever = HybridRetriever(vector_store, cache)
        context_chunks = retriever.retrieve(req.query, top_k=req.top_k)

        if not context_chunks:
            raise HTTPException(
                status_code=404,
                detail="No documents found for this query. Vector DB may be empty."
            )
        
        if req.stream:
            async def generate():
                full_response = ""
                for chunk in llm.generate(req.query, context_chunks, stream=True):
                    full_response += chunk
                    yield chunk
                cache.set(req.query, full_response)
            
            return StreamingResponse(generate(), media_type="text/plain")
        else:
            response = llm.generate(req.query, context_chunks, stream=False)
            cache.set(req.query, response)
            
            REQUEST_LATENCY.observe(time.time() - start)
            
            sources = []
            for c in context_chunks:
                try:
                    metadata = c.get('metadata', {})
                    sources.append({
                        "source": metadata.get('source', 'unknown'),
                        "doc_type": metadata.get('doc_type', 'unknown')
                    })
                except (KeyError, TypeError) as key_err:
                    print(f"Warning: Could not extract source from chunk: {key_err}")
                    continue
            
            return {
                "response": response,
                "sources": sources,
                "cached": False
            }
    
    except Exception as e:
        import traceback
        if config.DEBUG:
            print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/config")
async def get_config_endpoint():
    """Get current configuration (safe - no secrets)"""
    return config.display()

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(generate_latest(), media_type="text/plain")

@app.get("/health")
async def health(
    vector_store = Depends(get_vector_store),
    cache = Depends(get_cache_system)
):
    """Health check endpoint"""
    return {
        "status": "healthy",
        "environment": config.ENVIRONMENT,
        "vector_db": "connected",
        "cache": "active",
        "hot_collection_count": vector_store.hot_collection.count(),
        "cold_collection_count": vector_store.cold_collection.count()
    }

@app.get("/")
async def root():
    """API root with documentation links"""
    return {
        "message": "Nigerian Finance RAG API",
        "environment": config.ENVIRONMENT,
        "docs": "/docs",
        "config": "/config",
        "health": "/health",
        "metrics": "/metrics"
    }

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    print(f"🚀 Starting Nigerian Finance RAG API ({config.ENVIRONMENT})...")
    print(f"📊 Config: {config.display()}")
    vector_store = get_vector_store()
    print(f"✓ Vector DB loaded: {vector_store.hot_collection.count()} hot chunks")
    print("✓ All services initialized")