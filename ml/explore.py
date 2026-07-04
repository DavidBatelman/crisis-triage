"""
ml/explore.py — Week 1, Step 3
Downloads HumAID and explores the data before training.

Run with:
  python ml/explore.py   (from the crisis-triage root)
  OR
  python3 explore.py     (from inside the ml/ folder)
"""

import json
import os
import sys

# Allow running from either crisis-triage/ or crisis-triage/ml/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datasets import load_dataset

# ── 1. Download ────────────────────────────────────────────────────────────────
# QCRI/HumAID-all has a metadata bug: dataset_info.json declares a 'dev' split
# but the actual parquet files only have train/validation/test.
# Loading splits individually with verification disabled is the clean workaround.
print("Downloading HumAID from Hugging Face...")
print("(Cached after first download — subsequent runs are instant)\n")

train_raw = load_dataset("QCRI/HumAID-all", split="train",      verification_mode="no_checks")
val_raw   = load_dataset("QCRI/HumAID-all", split="validation", verification_mode="no_checks")
test_raw  = load_dataset("QCRI/HumAID-all", split="test",       verification_mode="no_checks")
print("Loaded splits: train, validation, test\n")

# ── 2. Convert to pandas ───────────────────────────────────────────────────────
train_df = train_raw.to_pandas()
val_df   = val_raw.to_pandas()
test_df  = test_raw.to_pandas()

print("Dataset sizes:")
print(f"  Train:      {len(train_df):>6,} tweets")
print(f"  Validation: {len(val_df):>6,} tweets")
print(f"  Test:       {len(test_df):>6,} tweets")
print(f"  Total:      {len(train_df) + len(val_df) + len(test_df):>6,} tweets\n")

# ── 3. Look at the raw data ────────────────────────────────────────────────────
print("Columns:", list(train_df.columns))
print("\nSample rows:")
print(train_df[["tweet_text", "class_label"]].head(8).to_string(index=False))
print()

# ── 4. Class distribution ──────────────────────────────────────────────────────
print("Label distribution (train set):")
label_counts = train_df["class_label"].value_counts()
for label, count in label_counts.items():
    pct = count / len(train_df) * 100
    bar = "█" * int(pct)
    print(f"  {label:<45} {count:>5,}  ({pct:4.1f}%)  {bar}")
print()

# ── 5. Build label → integer mapping ──────────────────────────────────────────
unique_labels = sorted(train_df["class_label"].unique())
label2id = {label: idx for idx, label in enumerate(unique_labels)}
id2label = {str(idx): label for label, idx in label2id.items()}

print(f"Label → ID mapping ({len(label2id)} classes):")
for label, idx in label2id.items():
    print(f"  {idx:>2}: {label}")
print()

os.makedirs("ml/models", exist_ok=True)
with open("ml/models/label_mapping.json", "w") as f:
    json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)
print("Saved ml/models/label_mapping.json\n")

# ── 6. Save CSVs ──────────────────────────────────────────────────────────────
for df in [train_df, val_df, test_df]:
    df["label_id"] = df["class_label"].map(label2id)

os.makedirs("data/raw", exist_ok=True)
train_df.to_csv("data/raw/train.csv", index=False)
val_df.to_csv("data/raw/val.csv",     index=False)
test_df.to_csv("data/raw/test.csv",   index=False)
print("Saved data/raw/train.csv, val.csv, test.csv\n")

# ── 7. Tweet length stats ──────────────────────────────────────────────────────
train_df["char_len"] = train_df["tweet_text"].str.len()
print("Tweet length stats (chars):")
print(train_df["char_len"].describe().round(1).to_string())
over_400 = (train_df["char_len"] > 400).sum()
print(f"\nTweets over 400 chars: {over_400} ({over_400/len(train_df)*100:.1f}%)")
print("MAX_LEN=128 tokens in train.py is safe for this dataset.\n")

# ── 8. Chart ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x=label_counts.values, y=label_counts.index, palette="viridis", ax=ax)
ax.set_title("HumAID Label Distribution — Train Set", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Tweets")
ax.set_ylabel("Humanitarian Category")
for i, count in enumerate(label_counts.values):
    ax.text(count + 50, i, f"{count:,}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("data/raw/label_distribution.png", dpi=150)
print("Saved data/raw/label_distribution.png")
plt.show()

print("\n" + "="*55)
print("Exploration complete. Next: python ml/train.py")
print("="*55)