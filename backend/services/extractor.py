"""Structured extraction service — uses LLM to extract fields from opportunity emails."""

import logging
from typing import Optional

from shared.models import ExtractedOpportunity, OpportunityType, RawEmail, EmailClassification
from backend.services.llm_service import llm_json_call

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """Extract structured information from the following opportunity email.

Email Subject: {subject}
Email Sender: {sender}
Email Date: {date}
Classified As: {opportunity_type}

Email Body:
---
{body}
---

Extract the following fields into a JSON object. Use EXACT text from the email where possible. If a field is not present in the email, set it to null.

{{
  "title": "Opportunity title/name",
  "organization": "Organization/institution offering this",
  "deadline": "Deadline in ISO format YYYY-MM-DD if possible, or exact text from email. null if not mentioned.",
  "eligibility_conditions": ["List of eligibility requirements as strings, extracted verbatim from email"],
  "required_documents": ["List of required documents/materials to submit"],
  "application_link": "URL to apply or null",
  "contact_info": "Contact email/phone/person or null",
  "location": "Location or 'Remote' or null",
  "funding_amount": "Stipend/funding amount text or null",
  "description_summary": "2-3 sentence summary of the opportunity"
}}

IMPORTANT:
- Extract verbatim clauses from the email as evidence — do NOT paraphrase eligibility conditions
- If a deadline date is mentioned in any format, convert to YYYY-MM-DD
- If no deadline is explicitly stated, set deadline to null
- Return ONLY the JSON object"""


def extract_opportunity(email: RawEmail, classification: EmailClassification) -> Optional[ExtractedOpportunity]:
    """Extract structured fields from a classified opportunity email using LLM."""
    prompt = EXTRACTION_PROMPT.format(
        subject=email.subject,
        sender=email.sender,
        date=email.date or "Unknown",
        opportunity_type=classification.predicted_type.value,
        body=email.body[:3000],  # Truncate very long emails
    )

    data = llm_json_call(
        prompt,
        system_prompt="You extract structured data from student opportunity emails. Return only valid JSON.",
        temperature=0.05,
    )

    if data is None:
        logger.warning(f"LLM extraction failed for: {email.subject}")
        return _fallback_extraction(email, classification)

    try:
        return ExtractedOpportunity(
            email_subject=email.subject,
            email_sender=email.sender,
            title=data.get("title") or email.subject,
            organization=data.get("organization") or email.sender,
            opportunity_type=classification.predicted_type,
            deadline=data.get("deadline"),
            eligibility_conditions=data.get("eligibility_conditions") or [],
            required_documents=data.get("required_documents") or [],
            application_link=data.get("application_link"),
            contact_info=data.get("contact_info"),
            location=data.get("location"),
            funding_amount=data.get("funding_amount"),
            description_summary=data.get("description_summary") or "No summary available.",
            raw_email_snippet=email.body[:500],
            classification_confidence=classification.confidence,
        )
    except Exception as e:
        logger.error(f"Failed to build ExtractedOpportunity: {e}")
        return _fallback_extraction(email, classification)


def _fallback_extraction(email: RawEmail, classification: EmailClassification) -> ExtractedOpportunity:
    """Minimal extraction when LLM fails — uses just the raw email data."""
    return ExtractedOpportunity(
        email_subject=email.subject,
        email_sender=email.sender,
        title=email.subject,
        organization=email.sender,
        opportunity_type=classification.predicted_type,
        deadline=None,
        eligibility_conditions=[],
        required_documents=[],
        application_link=None,
        contact_info=None,
        location=None,
        funding_amount=None,
        description_summary=email.body[:200],
        raw_email_snippet=email.body[:500],
        classification_confidence=classification.confidence,
    )
