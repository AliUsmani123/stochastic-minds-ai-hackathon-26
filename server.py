"""FastAPI REST API server for OpportunityAI."""

import os
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from shared.models import AnalysisRequest, AnalysisResponse, RawEmail
from backend.services.ranker import analyze_emails
from backend.services.classifier import is_model_available
from backend.services.gmail_service import get_gmail_auth_url, exchange_code_for_token, fetch_emails

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="OpportunityAI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory token store (demo only — not for production)
_gmail_tokens: dict[str, str] = {}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": is_model_available(),
    }


@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze(request: AnalysisRequest):
    """Analyze a batch of emails against a student profile."""
    if not request.emails:
        raise HTTPException(status_code=400, detail="No emails provided")
    return analyze_emails(request.emails, request.profile)


@app.get("/api/auth/gmail")
def gmail_auth():
    """Get Gmail OAuth URL."""
    client_id = os.getenv("GOOGLE_CLIENT_ID")
    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/api/auth/gmail/callback")
    if not client_id:
        raise HTTPException(status_code=500, detail="GOOGLE_CLIENT_ID not configured")
    return {"auth_url": get_gmail_auth_url(client_id, redirect_uri)}


@app.get("/api/auth/gmail/callback")
def gmail_callback(code: str):
    """Handle Gmail OAuth callback."""
    client_id = os.getenv("GOOGLE_CLIENT_ID")
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET")
    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/api/auth/gmail/callback")

    if not client_id or not client_secret:
        raise HTTPException(status_code=500, detail="Google OAuth not configured")

    token_data = exchange_code_for_token(code, client_id, client_secret, redirect_uri)
    if not token_data:
        raise HTTPException(status_code=400, detail="Failed to exchange code for token")

    access_token = token_data.get("access_token")
    _gmail_tokens["default"] = access_token
    return {"status": "authenticated", "message": "Gmail connected successfully"}


@app.get("/api/emails")
def get_emails(max_results: int = 30, query: str = ""):
    """Fetch emails from connected Gmail account."""
    token = _gmail_tokens.get("default")
    if not token:
        raise HTTPException(status_code=401, detail="Gmail not connected. Complete OAuth first.")
    emails = fetch_emails(token, max_results=max_results, query=query)
    return {"emails": [e.model_dump() for e in emails], "count": len(emails)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
