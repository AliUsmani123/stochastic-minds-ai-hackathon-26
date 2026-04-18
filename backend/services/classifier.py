"""Email classifier service — loads DistilBERT or falls back to keyword-based classification."""

import os
import re
import json
import logging
from pathlib import Path
from typing import Optional

from shared.models import EmailClassification, OpportunityType, RawEmail

logger = logging.getLogger(__name__)

# Paths
MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "distilbert-opportunity-classifier"

# DistilBERT pipeline (loaded lazily)
_classifier_pipeline = None
_id_to_label: Optional[dict] = None
_model_available = False


def _load_model():
    """Try to load the fine-tuned DistilBERT model."""
    global _classifier_pipeline, _id_to_label, _model_available

    if not MODEL_DIR.exists():
        logger.warning(f"Model directory not found: {MODEL_DIR}. Using keyword fallback.")
        return

    try:
        from transformers import pipeline as hf_pipeline

        _classifier_pipeline = hf_pipeline(
            "text-classification",
            model=str(MODEL_DIR),
            tokenizer=str(MODEL_DIR),
            top_k=None,
            device=-1,  # CPU
        )
        # Load label map
        label_map_path = MODEL_DIR / "label_map.json"
        if label_map_path.exists():
            with open(label_map_path) as f:
                data = json.load(f)
                _id_to_label = {int(k): v for k, v in data.get("id_to_label", {}).items()}

        _model_available = True
        logger.info("DistilBERT classifier loaded successfully.")
    except Exception as e:
        logger.warning(f"Failed to load DistilBERT model: {e}. Using keyword fallback.")
        _model_available = False


def _ensure_model():
    global _model_available
    if _classifier_pipeline is None and not _model_available:
        _load_model()


# ---------- Keyword-based fallback ----------

OPPORTUNITY_PATTERNS = {
    OpportunityType.SCHOLARSHIP: [
        r'scholarship', r'financial aid', r'tuition waiver', r'funded',
        r'merit.?based', r'need.?based', r'award', r'grant',
    ],
    OpportunityType.INTERNSHIP: [
        r'internship', r'intern\b', r'summer training', r'work placement',
        r'trainee', r'co-?op\b',
    ],
    OpportunityType.COMPETITION: [
        r'competition', r'hackathon', r'contest', r'challenge',
        r'programming competition', r'case competition',
    ],
    OpportunityType.FELLOWSHIP: [
        r'fellowship', r'research program', r'visiting researcher',
        r'research assistant', r'post.?doc',
    ],
    OpportunityType.ADMISSION: [
        r'admission', r'enrollment', r'apply now for.*(ms|phd|master|doctoral)',
        r'exchange program', r'transfer',
    ],
    OpportunityType.WORKSHOP: [
        r'workshop', r'bootcamp', r'seminar', r'webinar', r'conference',
        r'training session',
    ],
}

DEADLINE_PATTERN = re.compile(
    r'deadline|last date|due date|closes? on|apply by|submit by|before|until',
    re.IGNORECASE,
)

APPLY_PATTERN = re.compile(
    r'apply here|application link|click here to apply|apply now|register here|sign up|submit.?application',
    re.IGNORECASE,
)


def _keyword_classify(text: str) -> EmailClassification:
    """Keyword-based classification fallback."""
    text_lower = text.lower()
    scores: dict[OpportunityType, float] = {}

    for opp_type, patterns in OPPORTUNITY_PATTERNS.items():
        count = sum(1 for p in patterns if re.search(p, text_lower))
        scores[opp_type] = count

    best_type = max(scores, key=scores.get)  # type: ignore
    best_count = scores[best_type]

    has_deadline = bool(DEADLINE_PATTERN.search(text_lower))
    has_apply = bool(APPLY_PATTERN.search(text_lower))

    # Heuristic confidence
    if best_count == 0:
        return EmailClassification(
            is_opportunity=False,
            confidence=0.7,
            predicted_type=OpportunityType.NOT_OPPORTUNITY,
            rejection_reason="No opportunity keywords detected",
        )

    confidence = min(0.95, 0.3 + best_count * 0.15 + (0.1 if has_deadline else 0) + (0.1 if has_apply else 0))
    is_opp = confidence >= 0.5

    return EmailClassification(
        is_opportunity=is_opp,
        confidence=round(confidence, 3),
        predicted_type=best_type if is_opp else OpportunityType.NOT_OPPORTUNITY,
        rejection_reason=None if is_opp else f"Low opportunity signal (confidence {confidence:.2f})",
    )


# ---------- Public API ----------

def classify_email(email: RawEmail) -> EmailClassification:
    """Classify an email as an opportunity type or not_opportunity."""
    text = f"{email.subject} [SEP] {email.body}"

    _ensure_model()

    if _model_available and _classifier_pipeline is not None:
        return _distilbert_classify(text)
    else:
        return _keyword_classify(text)


def _distilbert_classify(text: str) -> EmailClassification:
    """Classify using the fine-tuned DistilBERT model."""
    results = _classifier_pipeline(text[:512])
    # results is list of list of dicts: [[{"label": ..., "score": ...}, ...]]
    predictions = results[0]
    top = max(predictions, key=lambda x: x["score"])

    label_str = top["label"]
    confidence = round(top["score"], 4)

    # Map label string to OpportunityType
    try:
        opp_type = OpportunityType(label_str.lower())
    except ValueError:
        # Try from LABEL_X format
        if _id_to_label and label_str.startswith("LABEL_"):
            idx = int(label_str.split("_")[1])
            opp_type = OpportunityType(_id_to_label.get(idx, "not_opportunity"))
        else:
            opp_type = OpportunityType.NOT_OPPORTUNITY

    is_opp = opp_type != OpportunityType.NOT_OPPORTUNITY and confidence >= 0.5

    return EmailClassification(
        is_opportunity=is_opp,
        confidence=confidence,
        predicted_type=opp_type if is_opp else OpportunityType.NOT_OPPORTUNITY,
        rejection_reason=None if is_opp else f"Classified as {opp_type.value} with confidence {confidence:.2f}",
    )


def is_model_available() -> bool:
    """Check if the DistilBERT model is loaded."""
    _ensure_model()
    return _model_available
