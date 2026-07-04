"""
ml/eval.py — Week 2: Eval Harness

Benchmarks the trained model on the held-out TEST set (never seen during training).
Produces:
  - Per-class precision / recall / F1
  - Confidence calibration analysis
  - Confusion matrix
  - Failure analysis (sample of wrong predictions)
  - All results saved to ml/models/test_eval_results.json

This file is your permanent baseline. Every change in later weeks
(GPT-4o-mini comparison, clustering, etc.) gets measured against these numbers.

Run with:
  python3 eval.py   (from inside ml/)
  python ml/eval.py (from crisis-triage root)
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — works on all machines
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    ConfusionMatrixDisplay,
)
from sklearn.calibration import calibration_curve
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

MODEL_DIR  = "ml/models/distilbert-humaid"
LABEL_MAP  = "ml/models/label_mapping.json"
TEST_CSV   = "data/raw/test.csv"
OUT_DIR    = "ml/models"
BATCH_SIZE = 64   # larger batch = faster eval (no gradients needed)
MAX_LEN    = 128

# Auto-detect device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print(f"Device: {DEVICE}\n")

# ── Load label mapping ─────────────────────────────────────────────────────────
with open(LABEL_MAP) as f:
    mapping = json.load(f)
label2id = mapping["label2id"]
id2label = {int(k): v for k, v in mapping["id2label"].items()}
NUM_LABELS   = len(label2id)
target_names = [id2label[i] for i in range(NUM_LABELS)]

# ── Load test data ─────────────────────────────────────────────────────────────
print("Loading test set...")
test_df = pd.read_csv(TEST_CSV).dropna(subset=["tweet_text", "label_id"])
print(f"  {len(test_df):,} tweets\n")

# ── Dataset ────────────────────────────────────────────────────────────────────
class HumAIDDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts     = df["tweet_text"].tolist()
        self.labels    = df["label_id"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }

# ── Load model ─────────────────────────────────────────────────────────────────
print(f"Loading model from {MODEL_DIR}...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model     = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()
print("Model loaded.\n")

# ── Run inference ──────────────────────────────────────────────────────────────
loader = DataLoader(
    HumAIDDataset(test_df, tokenizer, MAX_LEN),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print(f"Running inference on {len(test_df):,} test tweets...")
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for i, batch in enumerate(loader):
        ids   = batch["input_ids"].to(DEVICE)
        mask  = batch["attention_mask"].to(DEVICE)
        out   = model(input_ids=ids, attention_mask=mask)

        # Softmax converts raw logits → probabilities that sum to 1
        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)

        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(batch["labels"].tolist())

        if (i + 1) % 10 == 0:
            print(f"  {(i+1) * BATCH_SIZE}/{len(test_df)} tweets processed...")

all_probs  = np.array(all_probs)   # shape: (n_samples, n_classes)
all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

# Confidence = probability of the predicted class
confidences = all_probs.max(axis=-1)

print(f"\nInference complete.\n")

# ── 1. Classification report ───────────────────────────────────────────────────
print("=" * 60)
print("TEST SET — Classification Report")
print("=" * 60)
report_str  = classification_report(all_labels, all_preds, target_names=target_names, digits=3)
report_dict = classification_report(all_labels, all_preds, target_names=target_names, digits=3, output_dict=True)
macro_f1    = f1_score(all_labels, all_preds, average="macro")
print(report_str)

# ── 2. Confidence stats ────────────────────────────────────────────────────────
print("=" * 60)
print("Confidence Score Distribution")
print("=" * 60)
correct_mask = (all_preds == all_labels)
print(f"  Mean confidence (all):       {confidences.mean():.3f}")
print(f"  Mean confidence (correct):   {confidences[correct_mask].mean():.3f}")
print(f"  Mean confidence (incorrect): {confidences[~correct_mask].mean():.3f}")
print(f"  % predictions > 90% conf:   {(confidences > 0.9).mean()*100:.1f}%")
print(f"  % predictions > 70% conf:   {(confidences > 0.7).mean()*100:.1f}%")
print(f"  % predictions < 50% conf:   {(confidences < 0.5).mean()*100:.1f}%\n")

# ── 3. Calibration analysis ────────────────────────────────────────────────────
# A well-calibrated model: when it says 80% confident, it's right ~80% of the time.
# Most models are overconfident — this is worth knowing and worth showing.
print("=" * 60)
print("Calibration Analysis")
print("=" * 60)

# Convert to binary: was the top prediction correct?
binary_correct = (all_preds == all_labels).astype(int)
fraction_of_positives, mean_predicted_value = calibration_curve(
    binary_correct, confidences, n_bins=10, strategy="uniform"
)

calibration_error = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
print(f"  Expected Calibration Error (ECE): {calibration_error:.4f}")
print(f"  (0.0 = perfect calibration, lower is better)")
print(f"  Interpretation: on average, model confidence is off by {calibration_error*100:.1f} percentage points\n")

# ── 4. Failure analysis ────────────────────────────────────────────────────────
# Sample of wrong predictions — organized by true label
# This is what you'd bring to a team review in a real job.
print("=" * 60)
print("Failure Analysis — Sample Wrong Predictions")
print("=" * 60)

wrong_idx   = np.where(~correct_mask)[0]
wrong_df    = test_df.iloc[wrong_idx].copy()
wrong_df["predicted"] = [id2label[p] for p in all_preds[wrong_idx]]
wrong_df["confidence"] = confidences[wrong_idx]

failures_by_class = {}
for true_label in target_names:
    subset = wrong_df[wrong_df["class_label"] == true_label].nlargest(3, "confidence")
    if len(subset) > 0:
        failures_by_class[true_label] = subset[["tweet_text", "predicted", "confidence"]].to_dict("records")
        print(f"\n  True: {true_label}")
        for row in failures_by_class[true_label]:
            tweet   = row["tweet_text"][:80] + "..." if len(row["tweet_text"]) > 80 else row["tweet_text"]
            print(f"    Predicted: {row['predicted']} (conf: {row['confidence']:.2f})")
            print(f"    Tweet: {tweet}")

# ── 5. Save all results ────────────────────────────────────────────────────────
results = {
    "test_macro_f1":       round(macro_f1, 4),
    "total_tweets":        len(test_df),
    "accuracy":            round(correct_mask.mean(), 4),
    "calibration_ece":     round(float(calibration_error), 4),
    "mean_confidence":     round(float(confidences.mean()), 4),
    "classification_report": report_dict,
    "confidence_buckets": {
        "above_90pct": round(float((confidences > 0.9).mean()), 4),
        "above_70pct": round(float((confidences > 0.7).mean()), 4),
        "below_50pct": round(float((confidences < 0.5).mean()), 4),
    },
}

out_path = os.path.join(OUT_DIR, "test_eval_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n\nSaved eval results to {out_path}")

# ── 6. Generate charts ─────────────────────────────────────────────────────────
print("Generating charts...")

fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# -- Chart 1: Per-class F1 bar chart --
ax1 = fig.add_subplot(gs[0, 0])
class_f1s  = [report_dict[name]["f1-score"] for name in target_names]
short_names = [n.replace("_", " ").replace("or ", "\nor ") for n in target_names]
colors = ["#e74c3c" if f < 0.65 else "#f39c12" if f < 0.80 else "#27ae60" for f in class_f1s]
bars = ax1.barh(short_names, class_f1s, color=colors)
ax1.axvline(x=macro_f1, color="navy", linestyle="--", linewidth=1.5, label=f"Macro avg ({macro_f1:.3f})")
ax1.set_xlim(0, 1.0)
ax1.set_xlabel("F1 Score")
ax1.set_title("Per-Class F1 Score\n(red < 0.65, orange < 0.80, green ≥ 0.80)", fontsize=11)
ax1.legend(fontsize=9)
for bar, val in zip(bars, class_f1s):
    ax1.text(val + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.3f}", va="center", fontsize=8)

# -- Chart 2: Calibration curve --
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
ax2.plot(mean_predicted_value, fraction_of_positives, "s-", color="#2980b9",
         linewidth=2, markersize=6, label=f"Model (ECE={calibration_error:.3f})")
ax2.fill_between(mean_predicted_value, fraction_of_positives, mean_predicted_value,
                 alpha=0.15, color="#2980b9")
ax2.set_xlabel("Mean Predicted Confidence")
ax2.set_ylabel("Fraction Correct")
ax2.set_title("Calibration Curve\n(closer to diagonal = better calibrated)", fontsize=11)
ax2.legend(fontsize=9)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.grid(True, alpha=0.3)

# -- Chart 3: Confidence distribution --
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(confidences[correct_mask],   bins=30, alpha=0.6, color="#27ae60", label="Correct predictions")
ax3.hist(confidences[~correct_mask],  bins=30, alpha=0.6, color="#e74c3c", label="Wrong predictions")
ax3.set_xlabel("Confidence Score")
ax3.set_ylabel("Count")
ax3.set_title("Confidence Distribution\nCorrect vs Wrong Predictions", fontsize=11)
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# -- Chart 4: Confusion matrix (normalised) --
ax4 = fig.add_subplot(gs[1, 1])
short_labels = [n[:8] for n in target_names]
cm = confusion_matrix(all_labels, all_preds, normalize="true")
im = ax4.imshow(cm, interpolation="nearest", cmap="Blues")
plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
ax4.set_xticks(range(NUM_LABELS))
ax4.set_yticks(range(NUM_LABELS))
ax4.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=7)
ax4.set_yticklabels(short_labels, fontsize=7)
ax4.set_title("Normalised Confusion Matrix\n(rows = true, cols = predicted)", fontsize=11)
ax4.set_xlabel("Predicted")
ax4.set_ylabel("True")

fig.suptitle(
    f"Crisis Triage — DistilBERT Eval on Test Set   |   Macro-F1: {macro_f1:.4f}   |   ECE: {calibration_error:.4f}",
    fontsize=13, fontweight="bold", y=0.98
)

chart_path = os.path.join(OUT_DIR, "test_eval_charts.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
print(f"Saved charts to {chart_path}")

print("\n" + "=" * 60)
print(f"EVAL COMPLETE")
print("=" * 60)
print(f"  Test macro-F1 : {macro_f1:.4f}")
print(f"  Accuracy      : {correct_mask.mean()*100:.2f}%")
print(f"  ECE           : {calibration_error:.4f}")
print(f"\nThese are your baseline numbers.")
print("Everything in Week 3+ gets compared against them.")
print(f"\nNext: python ml/gpt_compare.py  (Week 3 — GPT-4o-mini benchmark)")