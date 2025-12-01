# app/services/llm.py
from groq import Groq
from app.config import get_config

config = get_config()

class LLMService:
    def __init__(self):
        self.client = Groq(api_key=config.GROQ_API_KEY)
        self.model = config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE
        self.max_tokens = config.LLM_MAX_TOKENS
    
    def generate(self, query, chunks, stream=False):
        """Generate response using Groq/Llama"""
        
        # Build context
        context_parts = []
        for c in chunks:
            text = c.get('text') or c.get('content', '')
            metadata = c.get('metadata', {})
            source = metadata.get('source', 'Unknown')
            context_parts.append(f"[Source: {source}]\n{text}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""You are an expert on Nigerian financial regulations (CBN, NAICOM, FIRS, SEC).

Context Documents:
{context}

User Question: {query}

Instructions:
1. Answer using ONLY the provided context
2. Cite sources using [Source: filename]
3. If uncertain, say "Based on available documents..."
4. Be concise and specific

Answer:"""

        try:
            if stream:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stream=True
                )
                
                def stream_generator():
                    for chunk in response:
                        if chunk.choices[0].delta.content:
                            yield chunk.choices[0].delta.content
                
                return stream_generator()
            else:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stream=False
                )
                
                return response.choices[0].message.content
                
        except Exception as e:
            print(f"❌ LLM Error: {e}")
            return f"Error generating response: {str(e)}"