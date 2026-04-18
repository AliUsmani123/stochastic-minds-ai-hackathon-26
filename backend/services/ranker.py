"""Ranker service — orchestrates classification, extraction, scoring, and ranking."""

from typing import List

from shared.models import (
    RawEmail, StudentProfile, ExtractedOpportunity, ScoredOpportunity,
    EmailClassification, RejectedEmail, AnalysisResponse,
)
from backend.services.classifier import classify_email
from backend.services.extractor import extract_opportunity
from backend.services.scorer import (
    compute_relevance_score, compute_urgency_score, compute_completeness_score,
    compute_total_score, get_tier, generate_ranking_reason, generate_action_items,
)


def score_opportunity(opp: ExtractedOpportunity, profile: StudentProfile) -> ScoredOpportunity:
    """Score a single extracted opportunity against a student profile."""
    relevance = compute_relevance_score(opp, profile)
    urgency, days_until, is_expired = compute_urgency_score(opp)
    completeness = compute_completeness_score(opp)
    total = compute_total_score(relevance, urgency, completeness)
    tier = get_tier(total)
    reason = generate_ranking_reason(opp, profile, relevance, urgency, completeness, days_until, is_expired)
    actions = generate_action_items(opp, days_until, is_expired)

    return ScoredOpportunity(
        opportunity=opp,
        relevance_score=round(relevance, 1),
        urgency_score=round(urgency, 1),
        completeness_score=round(completeness, 1),
        total_score=total,
        tier=tier,
        ranking_reason=reason,
        action_items=actions,
        is_expired=is_expired,
        days_until_deadline=days_until,
    )


def analyze_emails(emails: List[RawEmail], profile: StudentProfile) -> AnalysisResponse:
    """Full pipeline: classify → extract → score → rank."""
    classified: list[tuple[RawEmail, EmailClassification]] = []
    rejected: list[RejectedEmail] = []
    opportunities: list[ExtractedOpportunity] = []

    # Step 1: Classify all emails
    for email in emails:
        classification = classify_email(email)
        classified.append((email, classification))

        if not classification.is_opportunity:
            rejected.append(RejectedEmail(
                subject=email.subject,
                sender=email.sender,
                predicted_type=classification.predicted_type.value,
                confidence=classification.confidence,
                rejection_reason=classification.rejection_reason,
            ))

    # Step 2: Extract structured data from opportunities
    for email, classification in classified:
        if classification.is_opportunity:
            extracted = extract_opportunity(email, classification)
            if extracted:
                opportunities.append(extracted)

    # Step 3: Score and rank
    scored: list[ScoredOpportunity] = []
    for opp in opportunities:
        scored_opp = score_opportunity(opp, profile)
        scored.append(scored_opp)

    # Step 4: Sort — non-expired first by score desc, then expired
    non_expired = [s for s in scored if not s.is_expired]
    expired = [s for s in scored if s.is_expired]
    non_expired.sort(key=lambda x: x.total_score, reverse=True)
    expired.sort(key=lambda x: x.total_score, reverse=True)

    ranked = non_expired + expired

    return AnalysisResponse(
        total_emails=len(emails),
        opportunities_found=len(opportunities),
        ranked_opportunities=ranked,
        rejected_emails=rejected,
    )
