# Phase 0 — Training Data Generation & DistilBERT Fine-Tuning

**For: Teammate running this on their laptop + Google Colab**
**Time estimate: ~1.5–2 hours total**
**Runs in parallel** with the rest of the app development.

---

## Prerequisites

- Python 3.10+ installed locally
- An LLM API key (one of: OpenAI, Google Gemini, or Groq)
- Google Colab account (free T4 GPU is sufficient)
- ~2 GB disk space for model files

Install local dependencies:
```bash
pip install litellm pandas
```

---

## Step 1: Generate Training Data (~30 min)

Create a file called `generate_training_data.py` on your machine and run it. This uses an LLM to generate realistic labeled student emails.

### 1a. Set your API key

```bash
# Pick ONE:
export OPENAI_API_KEY="sk-..."
# OR
export GEMINI_API_KEY="..."
# OR
export GROQ_API_KEY="gsk_..."
```

### 1b. Create and run the generation script

Save this as `generate_training_data.py`:

```python
#!/usr/bin/env python3
"""Generate synthetic labeled training data for the email opportunity classifier."""

import os
import json
import csv
import time
from litellm import completion

# === CONFIGURATION ===
# Change this to match your API key:
#   OpenAI:  "gpt-4o-mini"
#   Gemini:  "gemini/gemini-1.5-flash"
#   Groq:    "groq/llama-3.1-8b-instant"
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

OUTPUT_FILE = "training_emails.csv"
TEST_OUTPUT_FILE = "test_emails.csv"

CATEGORIES = {
    "not_opportunity": {
        "count": 120,
        "description": "Non-opportunity emails that university students commonly receive",
        "subtypes": [
            "LinkedIn/social media notifications (connection requests, endorsements, who viewed your profile)",
            "Marketing newsletters (tech news, product launches, promotional offers)",
            "University IT/admin notices (system maintenance, password reset, library updates)",
            "Alumni association bulletins and event recaps (NOT containing actionable opportunities)",
            "Course/LMS notifications (assignment grades, lecture uploads, forum posts)",
            "Spam/promotional (online courses ads, credit card offers, food delivery promos)",
        ]
    },
    "scholarship": {
        "count": 50,
        "description": "Scholarship and financial aid opportunities",
        "subtypes": [
            "Fully funded international scholarships (Fulbright, Chevening, DAAD, Erasmus)",
            "Local Pakistani scholarships (HEC, PEEF, university-specific merit/need)",
            "Corporate-sponsored scholarships (e.g., from banks, tech companies)",
            "Research grants and tuition waivers",
            "Partial scholarships with specific eligibility (CGPA, department, gender)",
        ]
    },
    "internship": {
        "count": 50,
        "description": "Internship and work placement opportunities",
        "subtypes": [
            "Software engineering summer internships (local and international tech companies)",
            "Management trainee/banking internship programs",
            "Research internships at universities or labs",
            "NGO/non-profit internships",
            "Remote internships for Pakistani students",
        ]
    },
    "competition": {
        "count": 40,
        "description": "Competitions, hackathons, and contests",
        "subtypes": [
            "University programming competitions (ACM-ICPC, SOFTEC, NASCON)",
            "Hackathons (MLH, Google, corporate-sponsored)",
            "Business plan/case competitions",
            "Research paper/poster competitions",
            "Innovation challenges (social impact, sustainability)",
        ]
    },
    "fellowship": {
        "count": 40,
        "description": "Fellowships and research programs",
        "subtypes": [
            "International research fellowships (DAAD, Commonwealth, JSPS)",
            "Local research fellowship programs",
            "Leadership/civic fellowships (Teach for Pakistan, Atlas Corps)",
            "Postgraduate research assistantships",
            "Summer research programs at international labs",
        ]
    },
    "admission": {
        "count": 30,
        "description": "Admission and enrollment opportunities",
        "subtypes": [
            "Graduate program admissions (MS/PhD at international universities)",
            "Exchange semester programs",
            "Transfer admission opportunities",
            "Professional certification program enrollments",
            "Dual-degree or articulation programs",
        ]
    },
    "workshop": {
        "count": 30,
        "description": "Workshops, bootcamps, seminars, and conferences",
        "subtypes": [
            "Technical workshops/bootcamps (AWS, Google Cloud, web development)",
            "Academic conferences with student tracks",
            "Career development seminars",
            "Soft skills/leadership webinars",
            "Industry-specific training sessions",
        ]
    },
}


def generate_batch(category: str, info: dict, batch_size: int = 10, batch_num: int = 0) -> list[dict]:
    """Generate a batch of labeled emails for a category."""
    subtypes_text = "\n".join(f"  - {s}" for s in info["subtypes"])

    prompt = f"""Generate exactly {batch_size} realistic emails that a Pakistani university student would receive.

Category: {category}
Description: {info["description"]}
Subtypes to include (vary across these):
{subtypes_text}

IMPORTANT RULES:
- Each email must have a realistic "subject" line and "body" text (100-300 words)
- Vary the sender names, organizations, writing styles, and formality levels
- For opportunity categories: include realistic details like deadlines, eligibility, links, requirements
- For not_opportunity: make them realistic non-opportunity emails that students get daily
- Use realistic dates in 2026 (April-December)
- Mix of Pakistani and international contexts
- Some emails should be well-formatted, some messy/forwarded/informal
- Batch {batch_num}: try to use different subtypes than previous batches

Return a JSON array of objects, each with:
- "subject": the email subject line
- "body": the email body text
- "label": "{category}"

Return ONLY the JSON array, no other text."""

    try:
        response = completion(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
            max_tokens=4000,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content

        # Parse JSON - handle both array and object wrapper
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            # LLM might wrap in {"emails": [...]}
            for key in parsed:
                if isinstance(parsed[key], list):
                    parsed = parsed[key]
                    break
        if not isinstance(parsed, list):
            print(f"  WARNING: Unexpected format for {category} batch {batch_num}")
            return []

        # Ensure label is set correctly
        for item in parsed:
            item["label"] = category

        return parsed

    except Exception as e:
        print(f"  ERROR generating {category} batch {batch_num}: {e}")
        return []


def main():
    all_data = []

    for category, info in CATEGORIES.items():
        total = info["count"]
        batch_size = 10
        num_batches = (total + batch_size - 1) // batch_size
        category_data = []

        print(f"\n{'='*50}")
        print(f"Generating {total} emails for: {category}")
        print(f"{'='*50}")

        for batch_num in range(num_batches):
            current_batch_size = min(batch_size, total - len(category_data))
            if current_batch_size <= 0:
                break

            print(f"  Batch {batch_num + 1}/{num_batches} ({current_batch_size} emails)...", end=" ")
            batch = generate_batch(category, info, current_batch_size, batch_num)
            category_data.extend(batch)
            print(f"Got {len(batch)} emails (total: {len(category_data)})")

            # Rate limiting
            time.sleep(1)

        all_data.extend(category_data[:total])
        print(f"  Final count for {category}: {min(len(category_data), total)}")

    # Shuffle
    import random
    random.shuffle(all_data)

    # Split: 80% training, 20% test
    split_idx = int(len(all_data) * 0.8)
    train_data = all_data[:split_idx]
    test_data = all_data[split_idx:]

    # Save training data
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "body", "label"])
        writer.writeheader()
        for row in train_data:
            writer.writerow({
                "subject": row.get("subject", ""),
                "body": row.get("body", ""),
                "label": row.get("label", ""),
            })
    print(f"\nTraining data saved: {OUTPUT_FILE} ({len(train_data)} samples)")

    # Save test data
    with open(TEST_OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "body", "label"])
        writer.writeheader()
        for row in test_data:
            writer.writerow({
                "subject": row.get("subject", ""),
                "body": row.get("body", ""),
                "label": row.get("label", ""),
            })
    print(f"Test data saved: {TEST_OUTPUT_FILE} ({len(test_data)} samples)")

    # Print distribution
    from collections import Counter
    train_dist = Counter(r["label"] for r in train_data)
    print(f"\nTraining distribution:")
    for label, count in sorted(train_dist.items()):
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
```

### 1c. Run it

```bash
python generate_training_data.py
```

This will produce:
- `training_emails.csv` (~290 samples)
- `test_emails.csv` (~70 samples)

**Check the CSV** — open it and scan a few rows per category to verify quality. If any category has poor samples, you can re-run just that category by modifying the script.

---

## Step 2: Fine-Tune DistilBERT on Google Colab (~45 min)

### 2a. Open Google Colab

Go to [colab.research.google.com](https://colab.research.google.com) and create a new notebook.

**IMPORTANT**: Go to Runtime → Change runtime type → Select **T4 GPU**.

### 2b. Upload training data

Upload `training_emails.csv` and `test_emails.csv` to Colab:
- Click the folder icon in the left sidebar
- Click the upload button
- Upload both CSV files

### 2c. Copy this entire code block into one cell and run it

```python
# ============================================================
# OpportunityAI — DistilBERT Fine-Tuning for Email Classification
# Run this entire cell on Google Colab with T4 GPU
# ============================================================

!pip install -q transformers datasets accelerate scikit-learn

import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json
import os

# -----------------------------------------------------------
# 1. Load and prepare data
# -----------------------------------------------------------
print("=" * 60)
print("Step 1: Loading data...")
print("=" * 60)

train_df = pd.read_csv("training_emails.csv")
test_df = pd.read_csv("test_emails.csv")

# Combine subject + body
train_df["text"] = train_df["subject"].fillna("") + " [SEP] " + train_df["body"].fillna("")
test_df["text"] = test_df["subject"].fillna("") + " [SEP] " + test_df["body"].fillna("")

# Label mapping
LABEL_MAP = {
    "not_opportunity": 0,
    "scholarship": 1,
    "internship": 2,
    "competition": 3,
    "fellowship": 4,
    "admission": 5,
    "workshop": 6,
}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_LABELS = len(LABEL_MAP)

train_df["label_id"] = train_df["label"].map(LABEL_MAP)
test_df["label_id"] = test_df["label"].map(LABEL_MAP)

# Drop any rows with unmapped labels
train_df = train_df.dropna(subset=["label_id"])
test_df = test_df.dropna(subset=["label_id"])
train_df["label_id"] = train_df["label_id"].astype(int)
test_df["label_id"] = test_df["label_id"].astype(int)

print(f"Training samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")
print(f"\nTraining distribution:")
print(train_df["label"].value_counts())

# -----------------------------------------------------------
# 2. Tokenize
# -----------------------------------------------------------
print("\n" + "=" * 60)
print("Step 2: Tokenizing...")
print("=" * 60)

MODEL_NAME = "distilbert-base-uncased"
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=512,
    )

train_dataset = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
test_dataset = Dataset.from_pandas(test_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))

train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
test_dataset = test_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

train_dataset.set_format("torch")
test_dataset.set_format("torch")

print(f"Tokenization complete.")
print(f"Train dataset: {len(train_dataset)} samples")
print(f"Test dataset: {len(test_dataset)} samples")

# -----------------------------------------------------------
# 3. Fine-tune
# -----------------------------------------------------------
print("\n" + "=" * 60)
print("Step 3: Fine-tuning DistilBERT...")
print("=" * 60)

model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=ID_TO_LABEL,
    label2id=LABEL_MAP,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_steps=10,
    warmup_steps=50,
    fp16=True,  # T4 supports mixed precision
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

print("Starting training...")
trainer.train()
print("Training complete!")

# -----------------------------------------------------------
# 4. Evaluate
# -----------------------------------------------------------
print("\n" + "=" * 60)
print("Step 4: Evaluating...")
print("=" * 60)

predictions = trainer.predict(test_dataset)
preds = np.argmax(predictions.predictions, axis=-1)
labels = predictions.label_ids

print(f"\nAccuracy: {accuracy_score(labels, preds):.4f}")
print(f"\nClassification Report:")
print(classification_report(labels, preds, target_names=list(LABEL_MAP.keys())))

print(f"\nConfusion Matrix:")
cm = confusion_matrix(labels, preds)
print(cm)

# -----------------------------------------------------------
# 5. Save model
# -----------------------------------------------------------
print("\n" + "=" * 60)
print("Step 5: Saving model...")
print("=" * 60)

SAVE_DIR = "./distilbert-opportunity-classifier"
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

# Save label map for reference
with open(os.path.join(SAVE_DIR, "label_map.json"), "w") as f:
    json.dump({"label_map": LABEL_MAP, "id_to_label": ID_TO_LABEL}, f, indent=2)

print(f"\nModel saved to: {SAVE_DIR}")
print(f"Files in directory:")
for f_name in os.listdir(SAVE_DIR):
    size = os.path.getsize(os.path.join(SAVE_DIR, f_name))
    print(f"  {f_name} ({size / 1024:.1f} KB)")

# -----------------------------------------------------------
# 6. Quick inference test
# -----------------------------------------------------------
print("\n" + "=" * 60)
print("Step 6: Quick inference test...")
print("=" * 60)

test_emails = [
    "Fulbright Scholarship 2026 Applications Open [SEP] Apply now for the Fulbright scholarship program. Deadline: June 30, 2026. Eligibility: Pakistani nationals with CGPA 3.0+",
    "Your weekly LinkedIn digest [SEP] You have 3 new connection requests and 5 people viewed your profile this week.",
    "Google Summer Internship 2026 [SEP] We are hiring software engineering interns for summer 2026. Strong coding skills required. Apply at careers.google.com",
    "SOFTEC 2026 Programming Competition [SEP] Register your team for Pakistan's largest IT competition. Categories: Speed programming, App development. Deadline: May 1",
]

from transformers import pipeline
classifier_pipeline = pipeline("text-classification", model=SAVE_DIR, tokenizer=SAVE_DIR, top_k=None)

for email_text in test_emails:
    results = classifier_pipeline(email_text[:512])
    top = max(results[0], key=lambda x: x["score"])
    print(f"\n  Input: {email_text[:80]}...")
    print(f"  Predicted: {top['label']} (confidence: {top['score']:.3f})")

print("\n" + "=" * 60)
print("DONE! Download the model folder and copy to your project.")
print("=" * 60)
```

### 2d. Wait for training to complete

Training should take **15–25 minutes** on a T4 GPU with ~300 samples.

Watch the output for:
- Per-epoch accuracy (should increase each epoch)
- Final test accuracy (target: **≥ 85%**)
- Per-class F1 scores (watch for any class significantly below 0.80)

**If accuracy is below 80%:**
- Re-run data generation with more samples for the weak classes
- Try 7–8 epochs instead of 5
- Check if the CSV had formatting issues

---

## Step 3: Download the Model (~5 min)

### 3a. Zip and download from Colab

Add a new cell and run:

```python
!zip -r distilbert-opportunity-classifier.zip distilbert-opportunity-classifier/
from google.colab import files
files.download("distilbert-opportunity-classifier.zip")
```

### 3b. Place in the project

1. Unzip the downloaded file
2. Copy the entire `distilbert-opportunity-classifier/` folder to the project:

```
SOFTEC/
└── models/
    └── distilbert-opportunity-classifier/
        ├── config.json
        ├── model.safetensors
        ├── tokenizer_config.json
        ├── tokenizer.json
        ├── vocab.txt
        ├── special_tokens_map.json
        └── label_map.json
```

3. Tell the team: **"Model is ready!"** — the app will auto-detect it on next startup.

---

## Step 4: Also copy the test data

Copy `training_emails.csv` and `test_emails.csv` to the project `data/` folder:

```
SOFTEC/
└── data/
    ├── training_emails.csv
    ├── test_emails.csv
    ├── sample_emails.json     (already exists)
    └── sample_profiles.json   (already exists)
```

---

## Verification Checklist

- [ ] `training_emails.csv` has ~290+ rows across 7 labels
- [ ] `test_emails.csv` has ~70+ rows across 7 labels
- [ ] DistilBERT final accuracy ≥ 85%
- [ ] Per-class F1 ≥ 0.75 for all classes (especially `not_opportunity`)
- [ ] Quick inference test shows correct predictions for 4/4 test emails
- [ ] Model folder has `config.json`, `model.safetensors`, `tokenizer_config.json`, `vocab.txt`
- [ ] Model folder copied to `SOFTEC/models/distilbert-opportunity-classifier/`

---

## Troubleshooting

**"Out of memory" on Colab:**
- Reduce `per_device_train_batch_size` to 8
- Reduce `max_length` to 256

**Low accuracy (< 80%):**
- Check CSV for corrupted/empty rows
- Increase training data (run generation script again with higher counts)
- Increase epochs to 7–8
- Check if `not_opportunity` samples are too similar to `workshop` or `admission`

**LLM generation script errors:**
- If rate limited, increase `time.sleep()` between batches
- If JSON parsing fails, the script will skip that batch — just re-run to fill gaps
- Try a different model (e.g., switch from `gpt-4o-mini` to `gemini/gemini-1.5-flash`)

**Colab disconnects:**
- Save checkpoint: the trainer saves per-epoch, so you can resume from `./results/checkpoint-*`
- To resume: change `TrainingArguments` to include `resume_from_checkpoint="./results/checkpoint-XXX"`
