# OpportunityAI — Setup Guide

## Prerequisites

- **Python 3.10+**
- An LLM API key (one of: OpenAI, Google Gemini, or Groq)
- (Optional) Google Cloud project with Gmail API enabled for Gmail integration
- (Required) DistilBERT model from Phase 0 in `models/` directory

---

## Quick Start

### 1. Clone and install dependencies

```bash
cd SOFTEC
pip install -r requirements.txt
```

> **Note on PyTorch**: If you're on CPU only, `pip install torch` will install the CPU version (~200MB). If pip is slow, use:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

### 2. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your API key. You only need ONE LLM provider:

| Provider | Key to set | Model value |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Google Gemini | `GEMINI_API_KEY` | `gemini/gemini-1.5-flash` |
| Groq | `GROQ_API_KEY` | `groq/llama-3.1-8b-instant` |

### 3. Place the DistilBERT model (from Phase 0)

Your teammate should provide a folder called `distilbert-opportunity-classifier/` from Phase 0 (see **PHASE0_TEAMMATE.md**).

Place it at:
```
SOFTEC/
└── models/
    └── distilbert-opportunity-classifier/
        ├── config.json
        ├── model.safetensors
        ├── tokenizer_config.json
        ├── tokenizer.json (or vocab.txt)
        ├── special_tokens_map.json
        └── label_map.json
```

**If the model is not yet ready**, the app will still work using a keyword-based fallback classifier. You'll see a warning in the sidebar.

### 4. Run the Streamlit app (primary demo)

```bash
streamlit run app.py
```

Opens at http://localhost:8501

### 5. (Optional) Run the FastAPI server

```bash
python server.py
```

Runs at http://localhost:8000 — API docs at http://localhost:8000/docs

---

## Project Structure

```
SOFTEC/
├── app.py                    ← Run this (Streamlit UI)
├── server.py                 ← Optional (FastAPI REST API)
├── shared/
│   └── models.py             ← All Pydantic data models
├── backend/
│   └── services/
│       ├── classifier.py     ← DistilBERT + keyword fallback
│       ├── extractor.py      ← LLM-based field extraction
│       ├── llm_service.py    ← LiteLLM wrapper
│       ├── scorer.py         ← Deterministic scoring (3 dimensions)
│       ├── ranker.py         ← Orchestrator (classify → extract → score → rank)
│       └── gmail_service.py  ← Gmail API integration
├── data/
│   ├── sample_emails.json    ← 15 pre-loaded demo emails
│   └── sample_profiles.json  ← 3 sample student profiles
├── models/
│   └── distilbert-opportunity-classifier/  ← FROM PHASE 0
├── requirements.txt
├── .env.example
├── .env                      ← Your local config (create from .env.example)
├── PLAN.md
├── PHASE0_TEAMMATE.md
└── SETUP.md                  ← You are here
```

---

## Environment Variables Reference

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | One of these | OpenAI API key |
| `GEMINI_API_KEY` | One of these | Google Gemini API key |
| `GROQ_API_KEY` | One of these | Groq API key |
| `LLM_MODEL` | Yes | Model identifier (e.g., `gpt-4o-mini`, `gemini/gemini-1.5-flash`) |
| `GOOGLE_CLIENT_ID` | For Gmail | Google OAuth 2.0 client ID |
| `GOOGLE_CLIENT_SECRET` | For Gmail | Google OAuth 2.0 client secret |
| `GOOGLE_REDIRECT_URI` | For Gmail | OAuth redirect URI (default: `http://localhost:8000/api/auth/gmail/callback`) |

---

## Gmail Setup (Optional)

If you want live Gmail integration for the demo:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or use existing)
3. Enable the **Gmail API**
4. Go to **Credentials** → Create **OAuth 2.0 Client ID**
   - Application type: Web application
   - Authorized redirect URIs: `http://localhost:8000/api/auth/gmail/callback`
5. Download the client ID and secret, add to `.env`
6. Go to **OAuth consent screen** → Add your Gmail account as a test user (since the app won't be verified)
7. Run both `server.py` (for OAuth callback) and `app.py` (for UI)

**If Gmail setup is too complex**, just use the "Paste emails" or "Load sample emails" options in the UI. The demo works perfectly without Gmail.

---

## What the Model Directory Must Contain

From Phase 0, the `models/distilbert-opportunity-classifier/` folder needs these files:

| File | Description |
|---|---|
| `config.json` | Model config (num_labels=7, architecture, etc.) |
| `model.safetensors` | Trained weights (~260MB) |
| `tokenizer_config.json` | Tokenizer settings |
| `tokenizer.json` or `vocab.txt` | Vocabulary file |
| `special_tokens_map.json` | Special tokens |
| `label_map.json` | `{"label_map": {...}, "id_to_label": {...}}` |

**label_map.json example:**
```json
{
  "label_map": {
    "not_opportunity": 0,
    "scholarship": 1,
    "internship": 2,
    "competition": 3,
    "fellowship": 4,
    "admission": 5,
    "workshop": 6
  },
  "id_to_label": {
    "0": "not_opportunity",
    "1": "scholarship",
    "2": "internship",
    "3": "competition",
    "4": "fellowship",
    "5": "admission",
    "6": "workshop"
  }
}
```

---

## Troubleshooting

**"Using keyword fallback" warning:**
- The DistilBERT model isn't found at `models/distilbert-opportunity-classifier/`
- Either your teammate hasn't finished Phase 0, or the path is wrong
- The app still works — just with lower classification accuracy

**LLM extraction fails:**
- Check your API key in `.env`
- Check the `LLM_MODEL` value matches your provider
- Look at terminal output for error messages from LiteLLM

**Streamlit won't start:**
- Ensure you're in the `SOFTEC/` directory when running `streamlit run app.py`
- Check `pip list` for all dependencies

**Torch installation is slow:**
- Use CPU-only: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
