"""
backend/app/classifier.py

Loads your fine-tuned DistilBERT model once at startup and exposes
a classify() function the rest of the backend calls.

Key design decisions:
  - Model loads once into memory when the server starts (not per-request)
    Loading a 250MB model per request would make the API unusably slow.
  - Returns both the predicted label AND the full probability distribution
    so the frontend can show confidence scores and the eval dashboard
    can display calibration data.
  - Thread-safe for FastAPI's async context.
"""

import json
import os
from typing import Dict, Tuple

import torch
import numpy as np
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

# Resolve paths relative to project root
ROOT      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(ROOT, "ml", "models", "distilbert-humaid")
LABEL_MAP = os.path.join(ROOT, "ml", "models", "label_mapping.json")

# Auto-detect best available device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


class CrisisClassifier:
    """
    Singleton classifier — instantiated once at server startup.
    Call classify(text) to get a prediction.
    """

    def __init__(self):
        print(f"[classifier] Loading model from {MODEL_DIR}...")
        print(f"[classifier] Device: {DEVICE}")

        with open(LABEL_MAP) as f:
            mapping = json.load(f)
        self.label2id  = mapping["label2id"]
        self.id2label  = {int(k): v for k, v in mapping["id2label"].items()}
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
        self.model     = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
        self.model.to(DEVICE)
        self.model.eval()

        print(f"[classifier] Ready. {len(self.id2label)} classes.")

    def classify(self, text: str) -> Dict:
        """
        Classify a single text string.

        Returns:
            {
                "label":      "injured_or_dead_people",
                "confidence": 0.923,
                "all_probs":  {"caution_and_advice": 0.012, ...}
            }
        """
        enc = self.tokenizer(
            text,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)

        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).logits

        probs      = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_id    = int(probs.argmax())
        confidence = float(probs[pred_id])
        label      = self.id2label[pred_id]

        all_probs = {
            self.id2label[i]: round(float(p), 4)
            for i, p in enumerate(probs)
        }

        return {
            "label":      label,
            "confidence": round(confidence, 4),
            "all_probs":  all_probs,
        }

    def classify_batch(self, texts: list, batch_size: int = 32) -> list:
        """
        Classify a list of texts efficiently in batches.
        Used by the seed script to pre-classify all 76k tweets.
        """
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc   = self.tokenizer(
                batch,
                max_length=128,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            input_ids      = enc["input_ids"].to(DEVICE)
            attention_mask = enc["attention_mask"].to(DEVICE)

            with torch.no_grad():
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).logits

            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for row in probs:
                pred_id    = int(row.argmax())
                confidence = float(row[pred_id])
                label      = self.id2label[pred_id]
                all_probs  = {
                    self.id2label[j]: round(float(p), 4)
                    for j, p in enumerate(row)
                }
                results.append({
                    "label":      label,
                    "confidence": round(confidence, 4),
                    "all_probs":  all_probs,
                })
        return results


# Module-level singleton — imported by main.py and routers
# The model loads once when this module is first imported
classifier = CrisisClassifier()