# OpportunityAI — Development Plan

**AI-Powered Student Email Opportunity Scanner & Ranker**

## Overview

Streamlit + FastAPI application that scans student emails, uses a **custom fine-tuned DistilBERT multi-class classifier** to detect and categorize opportunities, uses LLM for structured field extraction, and runs a **deterministic weighted scoring engine** to produce a ranked, evidence-backed priority list with action checklists.

---

## Tech Stack

| Layer | Technology | Rationale |
|---|---|---|
| Frontend | **Streamlit** | Fastest data-heavy UI prototyping |
| Backend API | **FastAPI** (Python) | Async, Pydantic-native REST API |
| **ML Classifier** | **Fine-tuned DistilBERT** (HuggingFace Transformers) | Custom multi-class: 7 classes (not_opportunity + 6 types) |
| Training Env | **Google Colab T4 GPU** | Fine-tuning in parallel, ~20 min training |
| Training Data | **LLM-generated synthetic labeled emails** | ~400 labeled samples, generated offline |
| LLM (extraction only) | **LiteLLM** (OpenAI / Gemini / Groq) | Structured field extraction from opportunity emails |
| Email Ingestion | **Gmail API** (pull-based OAuth 2.0) | Real emails; manual paste as fallback |
| Scoring Engine | **Deterministic weighted formula** | Transparent, explainable, no LLM dependency |
| Data Models | **Pydantic v2** | Validation + structured output targets |

---

## Architecture

```
[Streamlit UI (app.py)] ──imports──> [Backend Services]
                                         ├── DistilBERT Classifier (loaded from models/)
                                         ├── LLM Extraction (LiteLLM — opportunities only)
                                         ├── Scoring Engine (deterministic)
                                         ├── Ranker (sort + tier)
                                         └── Gmail Service (optional OAuth)

[FastAPI (server.py)] ──imports──> [Same Backend Services]
    └── REST API for programmatic access

[Google Colab — PARALLEL TRACK]
    ├── Generate ~400 labeled emails via LLM
    ├── Fine-tune distilbert-base-uncased (7 classes)
    ├── Evaluate (accuracy + per-class F1)
    └── Export model → download to models/
```

**Data Flow:**
1. Student fills profile form in sidebar (form-based)
2. Emails input via paste, sample data, or Gmail OAuth
3. DistilBERT classifies each email → multi-class (scholarship/internship/competition/etc. or not_opportunity)
4. LLM extracts structured fields from classified opportunities (deadline, eligibility, docs, links)
5. Scoring engine evaluates each opportunity against student profile (3 dimensions)
6. Ranker sorts by score, groups into tiers, generates action checklists
7. UI displays tiered ranked list with evidence and next steps

---

## Classification Labels

| ID | Label | Description |
|---|---|---|
| 0 | `not_opportunity` | Spam, newsletters, notifications, admin emails |
| 1 | `scholarship` | Financial aid, merit/need-based awards, tuition waivers |
| 2 | `internship` | Summer internships, trainee programs, work placements |
| 3 | `competition` | Hackathons, coding contests, business competitions |
| 4 | `fellowship` | Research fellowships, visiting positions |
| 5 | `admission` | Admissions, enrollment, program applications |
| 6 | `workshop` | Bootcamps, workshops, seminars, webinars, conferences |

---

## Scoring Engine

**Three dimensions, each 0–100:**

### Relevance Score (weight: 0.40)
- +25 if opportunity type matches student's preferred types
- +20 if student CGPA meets extracted eligibility threshold
- +15 if skills overlap with opportunity requirements
- +15 if location matches preference
- +10 if degree/semester matches eligibility
- +15 if financial need aligns with funded opportunity

### Urgency Score (weight: 0.35)
| Days to Deadline | Score |
|---|---|
| Expired | 0 |
| ≤ 3 days | 100 |
| ≤ 7 days | 85 |
| ≤ 14 days | 70 |
| ≤ 30 days | 50 |
| > 30 days | 30 |
| No deadline | 40 |

### Completeness Score (weight: 0.25)
- +20 per present field: deadline, eligibility, application link, required docs, contact info
- +10 bonus if all 5 fields present (capped at 100)

**Total = 0.40 × relevance + 0.35 × urgency + 0.25 × completeness**

### Tiers
| Score Range | Tier |
|---|---|
| ≥ 75 | 🔴 Act Now |
| 50–74 | 🟡 Worth Pursuing |
| 25–49 | 🟢 Consider Later |
| < 25 | ⚪ Low Priority |

---

## Phase Breakdown

### Phase 0 — Data Gen + Model Training (parallel, on Colab)
**See PHASE0_TEAMMATE.md** — teammate runs this independently.
- Generate ~400 labeled email samples using LLM
- Fine-tune DistilBERT on Colab T4
- Evaluate and export model to `models/distilbert-opportunity-classifier/`

### Phase 1 — Foundation (~1.5 hrs)
- Project scaffolding, Pydantic models, requirements
- Gmail API integration + manual paste fallback

### Phase 2 — Classifier Integration (~30 min)
- Load DistilBERT model, implement classify_email()
- Keyword-based fallback if model not yet available

### Phase 3 — LLM Extraction (~1 hr)
- Structured field extraction for opportunity emails
- LiteLLM wrapper with retry + Pydantic validation

### Phase 4 — Scoring + Ranking (~1.5 hrs)
- Deterministic scorer with 3 dimensions
- Ranker with tiers and action item generation

### Phase 5 — Integration + UI (~1.5 hrs)
- FastAPI endpoints
- Streamlit UI with profile form, email input, results dashboard

### Phase 6 — Polish + Demo (~30 min)
- Pre-load sample data, smooth demo flow

---

## File Structure

```
SOFTEC/
├── app.py                          # Streamlit frontend (main demo entry)
├── server.py                       # FastAPI backend (REST API)
├── shared/
│   ├── __init__.py
│   └── models.py                   # All Pydantic data models
├── backend/
│   ├── __init__.py
│   └── services/
│       ├── __init__.py
│       ├── classifier.py           # DistilBERT + keyword fallback
│       ├── extractor.py            # LLM structured extraction
│       ├── llm_service.py          # LiteLLM wrapper
│       ├── scorer.py               # Deterministic scoring engine
│       ├── ranker.py               # Ranking and tiering
│       └── gmail_service.py        # Gmail API (optional)
├── data/
│   ├── sample_emails.json          # 15 demo emails
│   └── sample_profiles.json        # 3 sample student profiles
├── models/
│   └── distilbert-opportunity-classifier/  # ← from Phase 0
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer_config.json
│       ├── vocab.txt
│       └── special_tokens_map.json
├── PLAN.md
├── PHASE0_TEAMMATE.md
├── SETUP.md
├── requirements.txt
└── .env.example
```

---

## Decisions

- **DistilBERT** over BERT-base: half size, nearly same accuracy, faster CPU inference
- **Multi-class** (not binary): classifier output directly provides opportunity type, feeds extraction prompt
- **LLM only for extraction**: classification is 100% custom ML model
- **Keyword fallback**: always available if DistilBERT model isn't loaded yet
- **Streamlit imports services directly**: single-process demo, no CORS issues
- **FastAPI as additional API**: exists for programmatic access, not required for demo
- **Gmail pull-based**: simpler than webhooks, sufficient for demo
- **Manual paste always available**: insurance against OAuth issues
