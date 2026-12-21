from fastapi import FastAPI

app = FastAPI(title="ResearchPilot AI", version="0.1.0")

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "ResearchPilot AI"}