# app/monitoring/simple_dashboard.py
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    return """
    <html>
    <head><title>RAG Monitoring</title></head>
    <body>
        <h1>System Metrics</h1>
        <iframe src="/metrics" width="100%" height="600px"></iframe>
        <script>
            setInterval(() => location.reload(), 5000);
        </script>
    </body>
    </html>
    """