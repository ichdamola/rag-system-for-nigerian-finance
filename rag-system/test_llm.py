# test_llm.py
from app.services.llm import LLMService
import os
os.environ['GROQ_API_KEY'] = 'your-key-here'

llm = LLMService()

test_chunks = [
    {
        "text": "CBN requires minimum capital of N25 billion for banks.",
        "metadata": {"source": "test.pdf"}
    }
]

# Test non-streaming
result = llm.generate("What is the capital requirement?", test_chunks, stream=False)
print(f"Type: {type(result)}")
print(f"Result: {result}")