"""Deterministic scoring engine — evaluates opportunities against student profile."""

import re
from datetime import datetime, date
from typing import Optional

from shared.models import ExtractedOpportunity, StudentProfile, OpportunityType


def _parse_deadline(deadline_str: Optional[str]) -> Optional[date]:
    """Try to parse a deadline string into a date."""
    if not deadline_str:
        return None
    # Try ISO format first
    for fmt in ["%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y", "%B %d, %Y", "%b %d, %Y"]:
        try:
            return datetime.strptime(deadline_str.strip(), fmt).date()
        except ValueError:
            continue
    # Try to find a date-like pattern
    match = re.search(r'(\d{4})-(\d{1,2})-(\d{1,2})', deadline_str)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            pass
    return None


def compute_relevance_score(opp: ExtractedOpportunity, profile: StudentProfile) -> float:
    """Relevance score 0-100: how well does this opportunity match the student?"""
    score = 0.0

    # +25 if opportunity type matches preferred types
    if opp.opportunity_type in profile.preferred_opportunity_types:
        score += 25

    # +20 if CGPA meets eligibility (look for CGPA patterns in eligibility conditions)
    cgpa_met = True
    for cond in opp.eligibility_conditions:
        match = re.search(r'(?:cgpa|gpa|grade).?\s*(?:of\s+)?(?:at\s+least\s+)?(?:>=?\s*)?(\d+\.?\d*)', cond.lower())
        if match:
            required_cgpa = float(match.group(1))
            if profile.cgpa >= required_cgpa:
                score += 20
                cgpa_met = True
            else:
                cgpa_met = False
            break
    if cgpa_met and not any(re.search(r'cgpa|gpa', c.lower()) for c in opp.eligibility_conditions):
        score += 10  # No CGPA requirement = partial credit

    # +15 if skills overlap
    if profile.skills and opp.eligibility_conditions:
        opp_text = " ".join(opp.eligibility_conditions + [opp.description_summary]).lower()
        matching_skills = sum(1 for s in profile.skills if s.lower() in opp_text)
        if matching_skills > 0:
            score += min(15, matching_skills * 5)

    # +15 if location matches
    if opp.location and profile.location_preference.value != "any":
        loc_lower = opp.location.lower()
        if profile.location_preference.value == "remote" and "remote" in loc_lower:
            score += 15
        elif profile.location_preference.value == "local" and any(w in loc_lower for w in ["pakistan", "karachi", "lahore", "islamabad", "local"]):
            score += 15
        elif profile.location_preference.value == "international" and not any(w in loc_lower for w in ["pakistan", "local"]):
            score += 15

    # +10 if degree/semester fits
    if opp.eligibility_conditions:
        opp_text = " ".join(opp.eligibility_conditions).lower()
        degree_lower = profile.degree_program.lower()
        # Check if degree keywords appear
        for keyword in degree_lower.split():
            if len(keyword) > 2 and keyword in opp_text:
                score += 10
                break

    # +15 if financial need aligns with funded opportunity
    if profile.financial_need.value in ("high", "medium") and opp.funding_amount:
        score += 15
    elif profile.financial_need.value in ("high", "medium") and opp.opportunity_type == OpportunityType.SCHOLARSHIP:
        score += 10

    return min(100.0, score)


def compute_urgency_score(opp: ExtractedOpportunity) -> tuple[float, Optional[int], bool]:
    """Urgency score 0-100 based on deadline proximity. Returns (score, days_until, is_expired)."""
    deadline = _parse_deadline(opp.deadline)

    if deadline is None:
        return 40.0, None, False

    today = date.today()
    days_left = (deadline - today).days

    if days_left < 0:
        return 0.0, days_left, True
    elif days_left <= 3:
        return 100.0, days_left, False
    elif days_left <= 7:
        return 85.0, days_left, False
    elif days_left <= 14:
        return 70.0, days_left, False
    elif days_left <= 30:
        return 50.0, days_left, False
    else:
        return 30.0, days_left, False


def compute_completeness_score(opp: ExtractedOpportunity) -> float:
    """Completeness score 0-100: how actionable is the extracted info?"""
    score = 0.0

    if opp.deadline:
        score += 20
    if opp.eligibility_conditions:
        score += 20
    if opp.application_link:
        score += 20
    if opp.required_documents:
        score += 20
    if opp.contact_info:
        score += 20

    # Bonus if all 5 present
    if score == 100:
        score = 100  # Already capped
    elif score >= 80:
        score += 10

    return min(100.0, score)


def compute_total_score(relevance: float, urgency: float, completeness: float) -> float:
    """Weighted total score."""
    return round(0.40 * relevance + 0.35 * urgency + 0.25 * completeness, 2)


def get_tier(total_score: float) -> str:
    if total_score >= 75:
        return "Act Now"
    elif total_score >= 50:
        return "Worth Pursuing"
    elif total_score >= 25:
        return "Consider Later"
    else:
        return "Low Priority"


def generate_ranking_reason(
    opp: ExtractedOpportunity,
    profile: StudentProfile,
    relevance: float,
    urgency: float,
    completeness: float,
    days_until: Optional[int],
    is_expired: bool,
) -> str:
    """Generate a human-readable evidence-backed ranking reason."""
    reasons = []

    if is_expired:
        reasons.append("⚠️ EXPIRED — deadline has passed")
    elif days_until is not None:
        if days_until <= 3:
            reasons.append(f"🔴 URGENT — deadline in {days_until} day(s)!")
        elif days_until <= 7:
            reasons.append(f"🟡 Deadline in {days_until} days")
        elif days_until <= 30:
            reasons.append(f"Deadline in {days_until} days")

    if opp.opportunity_type in profile.preferred_opportunity_types:
        reasons.append(f"Matches your preferred type: {opp.opportunity_type.value}")

    # CGPA match
    for cond in opp.eligibility_conditions:
        match = re.search(r'(?:cgpa|gpa).?\s*(?:>=?\s*)?(\d+\.?\d*)', cond.lower())
        if match:
            req = float(match.group(1))
            if profile.cgpa >= req:
                reasons.append(f"Your CGPA ({profile.cgpa}) meets requirement ({req})")
            else:
                reasons.append(f"⚠️ Your CGPA ({profile.cgpa}) is below requirement ({req})")
            break

    if opp.funding_amount and profile.financial_need.value in ("high", "medium"):
        reasons.append(f"Offers funding: {opp.funding_amount}")

    if relevance >= 60:
        reasons.append("Strong profile match")
    elif relevance >= 30:
        reasons.append("Moderate profile match")

    if completeness >= 80:
        reasons.append("Complete information available — ready to apply")
    elif completeness < 40:
        reasons.append("Limited information — may need further research")

    return "; ".join(reasons) if reasons else "General opportunity detected"


def generate_action_items(
    opp: ExtractedOpportunity,
    days_until: Optional[int],
    is_expired: bool,
) -> list[str]:
    """Generate a practical action checklist."""
    items = []

    if is_expired:
        items.append("Check if deadline extension is available")
        items.append("Contact the organization for late submission options")
        return items

    if opp.required_documents:
        for doc in opp.required_documents:
            items.append(f"Prepare: {doc}")

    if opp.application_link:
        items.append(f"Visit application page: {opp.application_link}")
    elif opp.contact_info:
        items.append(f"Contact for application details: {opp.contact_info}")
    else:
        items.append("Search for the application page online")

    if opp.deadline:
        items.append(f"Submit application before {opp.deadline}")
        if days_until is not None and days_until <= 7:
            items.append("⚡ Set a reminder — deadline is very soon!")

    if not items:
        items.append("Review the email for further details")
        items.append("Research eligibility requirements")

    return items
