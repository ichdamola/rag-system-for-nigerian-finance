from sentence_transformers import CrossEncoder

class HybridRetriever:
    def __init__(self, vector_store, cache):
        self.vector_store = vector_store
        self.cache = cache
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def retrieve(self, query, top_k=12):
        # Cache layer
        cached = self.cache.get(query)
        if cached:
            return cached

        # Embedding
        embedding_list = self.vector_store.embedder.encode([query])
        if embedding_list is None or len(embedding_list) == 0 or embedding_list[0].size == 0:
            return []
        
        query_embedding = embedding_list[0].tolist()

        # Handle empty DB
        if self.vector_store.hot_collection.count() == 0:
            return []

        # Vector & keyword search
        vector_results = self.vector_store.hot_collection.query(
            query_embeddings=[query_embedding],
            n_results=50
        )

        keyword_results = self.vector_store.hot_collection.query(
            query_texts=[query],
            n_results=50
        )

        if not vector_results.get("ids") or not keyword_results.get("ids"):
            return []

        # RRF fusion
        fused_ids = self._rrf_fusion(vector_results, keyword_results)

        if not fused_ids:
            return []

        # Re-rank
        top_ids = fused_ids[:top_k]
        pairs = [[query, self._get_doc_text(i)] for i in top_ids]
        scores = self.reranker.predict(pairs)

        reranked = sorted(zip(top_ids, scores), key=lambda x: x[1], reverse=True)

        # Return full chunk objects
        docs = []
        for doc_id, _ in reranked:
            docs.append(self._fetch_chunk(doc_id))

        return docs

    def _rrf_fusion(self, vec_results, kw_results, k=60):
        scores = {}
        vec_ids = vec_results.get("ids", [[]])[0]
        kw_ids = kw_results.get("ids", [[]])[0]

        for rank, doc_id in enumerate(vec_ids):
            scores[doc_id] = scores.get(doc_id, 0) + 1/(k + rank)

        for rank, doc_id in enumerate(kw_ids):
            scores[doc_id] = scores.get(doc_id, 0) + 1/(k + rank)

        return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    def _fetch_chunk(self, doc_id):
        """Fetch full document + metadata from Chroma"""
        item = self.vector_store.hot_collection.get(ids=[doc_id])
        return {
            "id": doc_id,
            "text": item["documents"][0],  # Changed from "content" to "text"
            "metadata": item["metadatas"][0] if item["metadatas"] else {}
        }

    def _get_doc_text(self, doc_id):
        item = self.vector_store.hot_collection.get(ids=[doc_id])
        return item["documents"][0]
