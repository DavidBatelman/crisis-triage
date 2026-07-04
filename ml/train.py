"""
ml/train.py — Week 1, Step 4

Fine-tunes DistilBERT on HumAID's humanitarian categories.

Why DistilBERT and not just GPT-4?
  - Fine-tuning a small model on labeled data is often MORE accurate than
    prompting a large LLM for a well-defined classification task.
  - It's also 100x cheaper per inference at scale.
  - In Week 3 we add GPT-4o-mini as a comparison and benchmark them head-to-head.
    That comparison is a strong interview talking point — you'll have real numbers.

Expected training time:
  - NVIDIA GPU:      ~15-30 minutes
  - Apple M1/M2/M3:  ~30-60 minutes (MPS backend)
  - CPU only:        ~2-4 hours — start it before you sleep

Run with:
  python ml/train.py
"""

import json
import os
import sys

# Allow running from either crisis-triage/ or crisis-triage/ml/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    get_linear_schedule_with_warmup,
)

# ── Config ─────────────────────────────────────────────────────────────────────
# All tunable values in one place. Change these to experiment.
MODEL_NAME   = "distilbert-base-uncased"
MAX_LEN      = 128     # tweets are short; 128 is faster and enough
BATCH_SIZE   = 32      # reduce to 16 if you get memory errors
EPOCHS       = 3       # 3 epochs is standard for transformer fine-tuning
LR           = 2e-5    # standard fine-tuning learning rate
WARMUP_RATIO = 0.1     # 10% of steps used to ramp up LR — stabilises early training
SAVE_DIR     = "ml/models/distilbert-humaid"

# Auto-detect the best available device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"   # Apple Silicon
else:
    DEVICE = "cpu"

print(f"Device: {DEVICE}")
if DEVICE == "cpu":
    print("  No GPU detected. Training on CPU — this will take a few hours.")
    print("  Tip: reduce BATCH_SIZE to 16 if you get memory errors.\n")

# ── Load label mapping (created by explore.py) ─────────────────────────────────
with open("ml/models/label_mapping.json") as f:
    mapping = json.load(f)
label2id = mapping["label2id"]
id2label = {int(k): v for k, v in mapping["id2label"].items()}
NUM_LABELS = len(label2id)
print(f"Loaded {NUM_LABELS} label classes\n")

# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading data...")
train_df = pd.read_csv("data/raw/train.csv").dropna(subset=["tweet_text", "label_id"])
val_df   = pd.read_csv("data/raw/val.csv").dropna(subset=["tweet_text", "label_id"])
print(f"  Train: {len(train_df):,}  |  Val: {len(val_df):,}\n")

# ── Class weights ──────────────────────────────────────────────────────────────
# HumAID is imbalanced — common classes like "not_humanitarian" dominate.
# Class weights tell the loss function to penalise mistakes on rare classes
# more heavily, so the model doesn't just learn to predict the majority class.
# This is especially important here because rare classes (e.g. "missing_or_found_people")
# are often the most critical in a real disaster scenario.
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_LABELS),
    y=train_df["label_id"].values,
)
weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
print(f"Class weights range: {class_weights.min():.2f} – {class_weights.max():.2f}")
print("(Higher weight = rarer class = model penalised more for missing it)\n")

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

# ── Load tokenizer and model ───────────────────────────────────────────────────
print(f"Loading {MODEL_NAME}...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
)
model.to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded. Parameters: {n_params:,}\n")

# ── DataLoaders ────────────────────────────────────────────────────────────────
train_loader = DataLoader(
    HumAIDDataset(train_df, tokenizer, MAX_LEN),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
)
val_loader = DataLoader(
    HumAIDDataset(val_df, tokenizer, MAX_LEN),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
)

# ── Optimizer, scheduler, loss ─────────────────────────────────────────────────
optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps  = len(train_loader) * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)
scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
loss_fn      = torch.nn.CrossEntropyLoss(weight=weights_tensor)

# ── Training helpers ───────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, loss_fn):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for step, batch in enumerate(loader):
        ids   = batch["input_ids"].to(DEVICE)
        mask  = batch["attention_mask"].to(DEVICE)
        lbls  = batch["labels"].to(DEVICE)

        optimizer.zero_grad()
        out  = model(input_ids=ids, attention_mask=mask)
        loss = loss_fn(out.logits, lbls)
        loss.backward()

        # Gradient clipping prevents exploding gradients — standard for transformers
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds       = out.logits.argmax(dim=-1)
        correct    += (preds == lbls).sum().item()
        total      += lbls.size(0)

        if (step + 1) % 50 == 0:
            print(f"  step {step+1}/{len(loader)} | loss {loss.item():.4f} | acc {correct/total*100:.1f}%")

    return total_loss / len(loader), correct / total


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            out  = model(input_ids=ids, attention_mask=mask)
            preds = out.logits.argmax(dim=-1).cpu().tolist()
            lbls  = batch["labels"].tolist()
            all_preds.extend(preds)
            all_labels.extend(lbls)

    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return macro_f1, all_preds, all_labels

# ── Training loop ──────────────────────────────────────────────────────────────
print(f"Starting training: {EPOCHS} epochs | {len(train_loader)} steps/epoch")
print(f"Saving best model to: {SAVE_DIR}\n")

best_f1 = 0.0

for epoch in range(1, EPOCHS + 1):
    print(f"{'='*55}")
    print(f"  Epoch {epoch} / {EPOCHS}")
    print(f"{'='*55}")

    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn)
    val_f1, val_preds, val_labels = evaluate(model, val_loader)

    print(f"\n  Train loss: {train_loss:.4f}  |  Train acc: {train_acc*100:.2f}%")
    print(f"  Val macro-F1: {val_f1:.4f}")

    # Save only if this is the best model so far.
    # We use macro-F1 (not accuracy) because the dataset is imbalanced —
    # accuracy rewards predicting the majority class, F1 doesn't.
    if val_f1 > best_f1:
        best_f1 = val_f1
        os.makedirs(SAVE_DIR, exist_ok=True)
        model.save_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        print(f"  New best saved (F1: {best_f1:.4f})")
    else:
        print(f"  No improvement. Best so far: {best_f1:.4f}")

# ── Final report ───────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print("Final classification report (validation set):")
print(f"{'='*55}")
target_names = [id2label[i] for i in range(NUM_LABELS)]
print(classification_report(val_labels, val_preds, target_names=target_names, digits=3))

# Save the report — this is the artifact you reference in your README and interviews
report_dict = classification_report(
    val_labels, val_preds, target_names=target_names, digits=3, output_dict=True
)
with open("ml/models/baseline_val_report.json", "w") as f:
    json.dump({"best_val_macro_f1": best_f1, "report": report_dict}, f, indent=2)

print(f"\nTraining complete.")
print(f"  Best val macro-F1 : {best_f1:.4f}")
print(f"  Model saved to    : {SAVE_DIR}")
print(f"  Report saved to   : ml/models/baseline_val_report.json")
print(f"\nNext step: python ml/eval.py  (Week 2 — eval harness on held-out test set)")