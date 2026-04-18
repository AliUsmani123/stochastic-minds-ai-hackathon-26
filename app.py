"""OpportunityAI — Streamlit Frontend."""

import sys
import os
import json
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from shared.models import (
    StudentProfile, RawEmail, OpportunityType, FinancialNeed,
    LocationPreference, ScoredOpportunity, AnalysisResponse,
)
from backend.services.ranker import analyze_emails
from backend.services.classifier import is_model_available

# ---------- Page Config ----------
st.set_page_config(
    page_title="OpportunityAI — Student Email Scanner",
    page_icon="📧",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------- Helpers ----------

def load_sample_emails() -> list[dict]:
    path = DATA_DIR / "sample_emails.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


def load_sample_profiles() -> list[dict]:
    path = DATA_DIR / "sample_profiles.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


def tier_color(tier: str) -> str:
    return {
        "Act Now": "#FF4B4B",
        "Worth Pursuing": "#FFA500",
        "Consider Later": "#4CAF50",
        "Low Priority": "#9E9E9E",
    }.get(tier, "#9E9E9E")


def tier_emoji(tier: str) -> str:
    return {
        "Act Now": "🔴",
        "Worth Pursuing": "🟡",
        "Consider Later": "🟢",
        "Low Priority": "⚪",
    }.get(tier, "⚪")


# ---------- Sidebar: Student Profile ----------

st.sidebar.title("👤 Student Profile")

# Load sample profile button
sample_profiles = load_sample_profiles()
use_sample = False
if sample_profiles:
    if st.sidebar.button("Load Sample Profile"):
        sp = sample_profiles[0]
        st.session_state["profile_loaded"] = sp
        use_sample = True

defaults = st.session_state.get("profile_loaded", {})

name = st.sidebar.text_input("Name", value=defaults.get("name", "Student"))
degree = st.sidebar.text_input("Degree Program", value=defaults.get("degree_program", "BS Computer Science"))
semester = st.sidebar.slider("Semester", 1, 12, value=defaults.get("semester", 4))
cgpa = st.sidebar.slider("CGPA", 0.0, 4.0, value=float(defaults.get("cgpa", 3.0)), step=0.1)

skills_input = st.sidebar.text_input(
    "Skills (comma-separated)",
    value=", ".join(defaults.get("skills", ["Python", "Machine Learning"]))
)
skills = [s.strip() for s in skills_input.split(",") if s.strip()]

interests_input = st.sidebar.text_input(
    "Interests (comma-separated)",
    value=", ".join(defaults.get("interests", ["AI", "Data Science"]))
)
interests = [s.strip() for s in interests_input.split(",") if s.strip()]

opp_type_options = [t.value for t in OpportunityType if t != OpportunityType.NOT_OPPORTUNITY]
preferred_defaults = defaults.get("preferred_opportunity_types", ["scholarship", "internship", "competition"])
preferred_types = st.sidebar.multiselect(
    "Preferred Opportunity Types",
    options=opp_type_options,
    default=[p for p in preferred_defaults if p in opp_type_options],
)

financial_need = st.sidebar.selectbox(
    "Financial Need",
    options=[f.value for f in FinancialNeed],
    index=[f.value for f in FinancialNeed].index(defaults.get("financial_need", "medium")),
)

location_pref = st.sidebar.selectbox(
    "Location Preference",
    options=[l.value for l in LocationPreference],
    index=[l.value for l in LocationPreference].index(defaults.get("location_preference", "any")),
)

past_exp = st.sidebar.text_area(
    "Past Experience",
    value=defaults.get("past_experience", ""),
    height=80,
)

profile = StudentProfile(
    name=name,
    degree_program=degree,
    semester=semester,
    cgpa=cgpa,
    skills=skills,
    interests=interests,
    preferred_opportunity_types=[OpportunityType(t) for t in preferred_types],
    financial_need=FinancialNeed(financial_need),
    location_preference=LocationPreference(location_pref),
    past_experience=past_exp,
)

# ---------- Model status ----------
st.sidebar.markdown("---")
model_status = is_model_available()
if model_status:
    st.sidebar.success("✅ DistilBERT model loaded")
else:
    st.sidebar.warning("⚠️ Using keyword fallback (model not found)")


# ---------- Main Area ----------

st.title("📧 OpportunityAI")
st.markdown("**AI-powered student email opportunity scanner & ranker**")

tab_input, tab_results, tab_rejected = st.tabs(["📥 Email Input", "📊 Results", "🚫 Rejected"])

# ---------- Tab 1: Email Input ----------

with tab_input:
    st.subheader("Provide Emails to Analyze")

    input_method = st.radio(
        "Input method",
        ["Paste emails manually", "Load sample emails", "Upload JSON file"],
        horizontal=True,
    )

    emails_to_analyze: list[RawEmail] = []

    if input_method == "Load sample emails":
        samples = load_sample_emails()
        if not samples:
            st.warning("No sample emails found. Add `data/sample_emails.json` to the project.")
        else:
            st.success(f"Loaded {len(samples)} sample emails")
            for i, em in enumerate(samples):
                with st.expander(f"📩 {em.get('subject', f'Email {i+1}')}"):
                    st.markdown(f"**From:** {em.get('sender', 'Unknown')}")
                    st.markdown(f"**Date:** {em.get('date', 'N/A')}")
                    st.text(em.get("body", "")[:500])

            emails_to_analyze = [
                RawEmail(
                    subject=em.get("subject", ""),
                    sender=em.get("sender", "Unknown"),
                    body=em.get("body", ""),
                    date=em.get("date"),
                )
                for em in samples
            ]

    elif input_method == "Paste emails manually":
        st.markdown("Paste one or more emails below. Separate multiple emails with `---`.")
        raw_text = st.text_area(
            "Paste email text(s)",
            height=300,
            placeholder="Subject: Fulbright Scholarship 2026\nFrom: scholarships@usefp.org\n\nDear students, we are pleased to announce...\n\n---\n\nSubject: LinkedIn weekly digest\nFrom: notifications@linkedin.com\n\nYou have 3 new connection requests...",
        )

        if raw_text.strip():
            email_blocks = raw_text.split("---")
            for block in email_blocks:
                block = block.strip()
                if not block:
                    continue

                lines = block.split("\n")
                subject = ""
                sender = ""
                body_lines = []
                header_done = False

                for line in lines:
                    if not header_done:
                        if line.lower().startswith("subject:"):
                            subject = line.split(":", 1)[1].strip()
                        elif line.lower().startswith("from:"):
                            sender = line.split(":", 1)[1].strip()
                        elif line.lower().startswith("date:"):
                            pass  # could capture date
                        elif line.strip() == "":
                            header_done = True
                        else:
                            header_done = True
                            body_lines.append(line)
                    else:
                        body_lines.append(line)

                body = "\n".join(body_lines).strip()
                if not subject and body:
                    subject = body[:60] + "..."

                if body:
                    emails_to_analyze.append(RawEmail(
                        subject=subject or "(No subject)",
                        sender=sender or "Unknown",
                        body=body,
                    ))

            if emails_to_analyze:
                st.info(f"Parsed {len(emails_to_analyze)} email(s)")

    elif input_method == "Upload JSON file":
        uploaded = st.file_uploader("Upload a JSON file with email list", type=["json"])
        if uploaded:
            try:
                data = json.load(uploaded)
                if isinstance(data, list):
                    for em in data:
                        emails_to_analyze.append(RawEmail(
                            subject=em.get("subject", ""),
                            sender=em.get("sender", "Unknown"),
                            body=em.get("body", ""),
                            date=em.get("date"),
                        ))
                    st.success(f"Loaded {len(emails_to_analyze)} emails from JSON")
            except Exception as e:
                st.error(f"Failed to parse JSON: {e}")

    # Analyze button
    st.markdown("---")
    if emails_to_analyze:
        if st.button("🔍 Analyze Emails", type="primary", use_container_width=True):
            with st.spinner("Classifying emails and extracting opportunities..."):
                result = analyze_emails(emails_to_analyze, profile)
                st.session_state["analysis_result"] = result

            st.success(f"Analysis complete! Found {result.opportunities_found} opportunities out of {result.total_emails} emails.")
            st.info("Switch to the **Results** tab to see the ranked opportunities.")
    else:
        st.info("Select an input method and provide emails to analyze.")


# ---------- Tab 2: Results ----------

with tab_results:
    result: AnalysisResponse = st.session_state.get("analysis_result")

    if result is None:
        st.info("No analysis results yet. Go to the **Email Input** tab and analyze some emails.")
    else:
        # Summary
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Emails", result.total_emails)
        col2.metric("Opportunities Found", result.opportunities_found)
        col3.metric("Rejected", len(result.rejected_emails))

        act_now = sum(1 for s in result.ranked_opportunities if s.tier == "Act Now")
        col4.metric("Act Now!", act_now)

        st.markdown("---")

        if not result.ranked_opportunities:
            st.warning("No opportunities detected in the provided emails.")
        else:
            # Group by tier
            tiers_order = ["Act Now", "Worth Pursuing", "Consider Later", "Low Priority"]
            for tier_name in tiers_order:
                tier_items = [s for s in result.ranked_opportunities if s.tier == tier_name]
                if not tier_items:
                    continue

                st.subheader(f"{tier_emoji(tier_name)} {tier_name} ({len(tier_items)})")

                for i, scored in enumerate(tier_items):
                    opp = scored.opportunity
                    color = tier_color(tier_name)

                    with st.expander(
                        f"{'⏰ EXPIRED — ' if scored.is_expired else ''}"
                        f"{opp.title} — {opp.organization} "
                        f"(Score: {scored.total_score:.0f}/100)"
                    ):
                        # Score bars
                        score_col1, score_col2, score_col3, score_col4 = st.columns(4)
                        score_col1.metric("Total", f"{scored.total_score:.0f}")
                        score_col2.metric("Relevance", f"{scored.relevance_score:.0f}")
                        score_col3.metric("Urgency", f"{scored.urgency_score:.0f}")
                        score_col4.metric("Completeness", f"{scored.completeness_score:.0f}")

                        st.progress(scored.total_score / 100)

                        # Details
                        st.markdown(f"**Type:** `{opp.opportunity_type.value}`")

                        if opp.deadline:
                            deadline_text = opp.deadline
                            if scored.days_until_deadline is not None:
                                if scored.is_expired:
                                    deadline_text += f" (EXPIRED — {abs(scored.days_until_deadline)} days ago)"
                                else:
                                    deadline_text += f" ({scored.days_until_deadline} days left)"
                            st.markdown(f"**Deadline:** {deadline_text}")

                        if opp.funding_amount:
                            st.markdown(f"**Funding:** {opp.funding_amount}")

                        if opp.location:
                            st.markdown(f"**Location:** {opp.location}")

                        if opp.eligibility_conditions:
                            st.markdown("**Eligibility:**")
                            for cond in opp.eligibility_conditions:
                                st.markdown(f"- {cond}")

                        if opp.required_documents:
                            st.markdown("**Required Documents:**")
                            for doc in opp.required_documents:
                                st.markdown(f"- 📄 {doc}")

                        if opp.application_link:
                            st.markdown(f"**Apply:** [{opp.application_link}]({opp.application_link})")

                        if opp.contact_info:
                            st.markdown(f"**Contact:** {opp.contact_info}")

                        # Ranking reason
                        st.markdown("---")
                        st.markdown(f"**Why this ranking:** {scored.ranking_reason}")

                        # Action items
                        if scored.action_items:
                            st.markdown("**Action Checklist:**")
                            for j, item in enumerate(scored.action_items, 1):
                                st.checkbox(item, key=f"action_{i}_{j}_{tier_name}")

                        # Raw snippet
                        with st.popover("View original email"):
                            st.text(opp.raw_email_snippet)


# ---------- Tab 3: Rejected ----------

with tab_rejected:
    result = st.session_state.get("analysis_result")

    if result is None:
        st.info("No analysis results yet.")
    elif not result.rejected_emails:
        st.success("No emails were rejected — all were classified as opportunities!")
    else:
        st.subheader(f"Rejected Emails ({len(result.rejected_emails)})")
        st.markdown("These emails were classified as **not containing actionable opportunities**.")

        for rej in result.rejected_emails:
            with st.expander(f"🚫 {rej.subject} — from {rej.sender}"):
                st.markdown(f"**Predicted as:** `{rej.predicted_type}`")
                st.markdown(f"**Confidence:** {rej.confidence:.1%}")
                if rej.rejection_reason:
                    st.markdown(f"**Reason:** {rej.rejection_reason}")
