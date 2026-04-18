from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum


class OpportunityType(str, Enum):
    NOT_OPPORTUNITY = "not_opportunity"
    SCHOLARSHIP = "scholarship"
    INTERNSHIP = "internship"
    COMPETITION = "competition"
    FELLOWSHIP = "fellowship"
    ADMISSION = "admission"
    WORKSHOP = "workshop"


class FinancialNeed(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


class LocationPreference(str, Enum):
    LOCAL = "local"
    REMOTE = "remote"
    INTERNATIONAL = "international"
    ANY = "any"


# ---------- Input Models ----------

class StudentProfile(BaseModel):
    name: str = "Student"
    degree_program: str = "BS Computer Science"
    semester: int = Field(default=4, ge=1, le=12)
    cgpa: float = Field(default=3.0, ge=0.0, le=4.0)
    skills: List[str] = []
    interests: List[str] = []
    preferred_opportunity_types: List[OpportunityType] = []
    financial_need: FinancialNeed = FinancialNeed.MEDIUM
    location_preference: LocationPreference = LocationPreference.ANY
    past_experience: str = ""


class RawEmail(BaseModel):
    subject: str
    sender: str
    body: str
    date: Optional[str] = None


# ---------- Classification ----------

class EmailClassification(BaseModel):
    is_opportunity: bool
    confidence: float
    predicted_type: OpportunityType
    rejection_reason: Optional[str] = None


# ---------- Extraction ----------

class ExtractedOpportunity(BaseModel):
    email_subject: str
    email_sender: str
    title: str
    organization: str
    opportunity_type: OpportunityType
    deadline: Optional[str] = None
    eligibility_conditions: List[str] = []
    required_documents: List[str] = []
    application_link: Optional[str] = None
    contact_info: Optional[str] = None
    location: Optional[str] = None
    funding_amount: Optional[str] = None
    description_summary: str
    raw_email_snippet: str
    classification_confidence: float


# ---------- Scoring ----------

class ScoredOpportunity(BaseModel):
    opportunity: ExtractedOpportunity
    relevance_score: float
    urgency_score: float
    completeness_score: float
    total_score: float
    tier: str
    ranking_reason: str
    action_items: List[str]
    is_expired: bool = False
    days_until_deadline: Optional[int] = None


# ---------- API Request / Response ----------

class AnalysisRequest(BaseModel):
    emails: List[RawEmail]
    profile: StudentProfile


class RejectedEmail(BaseModel):
    subject: str
    sender: str
    predicted_type: str
    confidence: float
    rejection_reason: Optional[str] = None


class AnalysisResponse(BaseModel):
    total_emails: int
    opportunities_found: int
    ranked_opportunities: List[ScoredOpportunity]
    rejected_emails: List[RejectedEmail]
