"""Gmail API service — OAuth 2.0 pull-based email fetching."""

import os
import base64
import logging
from typing import Optional
from email.utils import parsedate_to_datetime

from shared.models import RawEmail

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


def get_gmail_auth_url(client_id: str, redirect_uri: str) -> str:
    """Generate the Google OAuth 2.0 authorization URL."""
    from urllib.parse import urlencode
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent",
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def exchange_code_for_token(code: str, client_id: str, client_secret: str, redirect_uri: str) -> Optional[dict]:
    """Exchange authorization code for access token."""
    import requests
    resp = requests.post("https://oauth2.googleapis.com/token", data={
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    })
    if resp.status_code == 200:
        return resp.json()
    logger.error(f"Token exchange failed: {resp.text}")
    return None


def fetch_emails(access_token: str, max_results: int = 30, query: str = "") -> list[RawEmail]:
    """Fetch recent emails from Gmail using the API."""
    import requests

    headers = {"Authorization": f"Bearer {access_token}"}

    # List messages
    params = {"maxResults": max_results}
    if query:
        params["q"] = query

    resp = requests.get(
        "https://gmail.googleapis.com/gmail/v1/users/me/messages",
        headers=headers,
        params=params,
    )
    if resp.status_code != 200:
        logger.error(f"Gmail list failed: {resp.text}")
        return []

    messages = resp.json().get("messages", [])
    emails = []

    for msg_ref in messages:
        msg_resp = requests.get(
            f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{msg_ref['id']}",
            headers=headers,
            params={"format": "full"},
        )
        if msg_resp.status_code != 200:
            continue

        msg_data = msg_resp.json()
        email = _parse_gmail_message(msg_data)
        if email:
            emails.append(email)

    return emails


def _parse_gmail_message(msg_data: dict) -> Optional[RawEmail]:
    """Parse a Gmail API message into a RawEmail."""
    headers = {h["name"].lower(): h["value"] for h in msg_data.get("payload", {}).get("headers", [])}

    subject = headers.get("subject", "(No subject)")
    sender = headers.get("from", "Unknown")
    date_str = headers.get("date")

    # Parse date
    email_date = None
    if date_str:
        try:
            dt = parsedate_to_datetime(date_str)
            email_date = dt.strftime("%Y-%m-%d")
        except Exception:
            email_date = date_str

    # Extract body
    body = _extract_body(msg_data.get("payload", {}))
    if not body:
        body = msg_data.get("snippet", "")

    return RawEmail(subject=subject, sender=sender, body=body, date=email_date)


def _extract_body(payload: dict) -> str:
    """Recursively extract plain text body from Gmail message payload."""
    mime_type = payload.get("mimeType", "")

    if mime_type == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")

    # Multipart — recurse
    parts = payload.get("parts", [])
    for part in parts:
        if part.get("mimeType") == "text/plain":
            data = part.get("body", {}).get("data", "")
            if data:
                return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")

    # Fallback: try first part
    for part in parts:
        result = _extract_body(part)
        if result:
            return result

    return ""
