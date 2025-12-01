# tests/load_test.py
from locust import HttpUser, task, between

class RAGUser(HttpUser):
    wait_time = between(1, 3)
    
    @task
    def query_system(self):
        self.client.post("/query", json={
            "query": "What are CBN's capital requirements for banks?",
            "stream": False
        })

# Run: locust -f tests/load_test.py --host=https://your-app.railway.app