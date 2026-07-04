"""
ml/gpt_compare.py — Week 3: GPT-4o-mini Benchmark

Runs GPT-4o-mini on a sample of the test set and compares it against
your fine-tuned DistilBERT on three dimensions:
  1. Accuracy (macro-F1)
  2. Cost ($ per 1000 tweets)
  3. Latency (seconds per tweet)

This comparison is one of the strongest talking points in your project.
You're not just using an LLM — you're making an engineering decision
between two approaches with real data to back it up.

Run with:
  python3 gpt_compare.py   (from inside ml/)

Cost estimate: ~$0.01-0.05 for 200 tweets. Genuinely negligible.
"""

import json
import os
import time
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics import f1_score, classification_report
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

# ── Setup ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

# Load .env so OPENAI_API_KEY is available
load_dotenv(os.path.join(ROOT, ".env"))

MODEL_DIR  = "ml/models/distilbert-humaid"
LABEL_MAP  = "ml/models/label_mapping.json"
TEST_CSV   = "data/raw/test.csv"
OUT_DIR    = "ml/models"

# How many tweets to benchmark. 200 is enough for statistically meaningful
# results and costs less than $0.05. Increase if you want more confidence.
SAMPLE_SIZE = 200
RANDOM_SEED = 42   # fixed seed so results are reproducible

# Auto-detect device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# ── Load label mapping ─────────────────────────────────────────────────────────
with open(LABEL_MAP) as f:
    mapping = json.load(f)
label2id    = mapping["label2id"]
id2label    = {int(k): v for k, v in mapping["id2label"].items()}
NUM_LABELS  = len(label2id)
target_names = [id2label[i] for i in range(NUM_LABELS)]

# ── Sample test set ────────────────────────────────────────────────────────────
# Stratified sample — equal representation from each class
print("Loading test set...")
test_df = pd.read_csv(TEST_CSV).dropna(subset=["tweet_text", "label_id"])

# Sample evenly across classes so the benchmark isn't skewed by class imbalance
samples_per_class = SAMPLE_SIZE // NUM_LABELS
sampled = (
    test_df.groupby("class_label", group_keys=False)
    .apply(lambda g: g.sample(min(len(g), samples_per_class), random_state=RANDOM_SEED))
)
sampled = sampled.reset_index(drop=True)
print(f"Sampled {len(sampled)} tweets ({samples_per_class} per class)\n")

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# PART 1: DistilBERT inference on the sample
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

class HumAIDDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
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

print("=" * 60)
print("PART 1: DistilBERT inference")
print("=" * 60)
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model     = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()

loader = DataLoader(HumAIDDataset(sampled, tokenizer), batch_size=32, shuffle=False, num_workers=0)

bert_preds, bert_labels, bert_latencies = [], [], []

distilbert_start = time.time()
with torch.no_grad():
    for batch in loader:
        t0   = time.time()
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        out  = model(input_ids=ids, attention_mask=mask)
        elapsed = time.time() - t0

        preds = out.logits.argmax(dim=-1).cpu().tolist()
        bert_preds.extend(preds)
        bert_labels.extend(batch["labels"].tolist())
        # Distribute batch latency per tweet
        bert_latencies.extend([elapsed / len(preds)] * len(preds))

distilbert_total = time.time() - distilbert_start
bert_f1          = f1_score(bert_labels, bert_preds, average="macro")
bert_avg_latency = np.mean(bert_latencies)

print(f"  Macro-F1       : {bert_f1:.4f}")
print(f"  Total time     : {distilbert_total:.1f}s for {len(sampled)} tweets")
print(f"  Avg latency    : {bert_avg_latency*1000:.1f}ms per tweet")
print(f"  Cost           : $0.00 (self-hosted)\n")

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# PART 2: GPT-4o-mini inference on the same sample
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

print("=" * 60)
print("PART 2: GPT-4o-mini inference")
print("=" * 60)

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("ERROR: OPENAI_API_KEY not found in .env file.")
    print("Make sure your .env file is in the crisis-triage root folder.")
    sys.exit(1)

client = OpenAI(api_key=api_key)

# This is the prompt engineering part — we give GPT the exact same label set
# your DistilBERT was trained on so the comparison is fair.
SYSTEM_PROMPT = """You are a crisis informatics classifier. 
Classify the given tweet into EXACTLY ONE of these categories:

- caution_and_advice
- displaced_people_and_evacuations
- infrastructure_and_utility_damage
- injured_or_dead_people
- missing_or_found_people
- not_humanitarian
- other_relevant_information
- requests_or_urgent_needs
- rescue_volunteering_or_donation_effort
- sympathy_and_support

Respond with ONLY the category name, nothing else. No explanation, no punctuation."""

gpt_preds      = []
gpt_latencies  = []
gpt_costs      = []
failed_tweets  = 0

# GPT-4o-mini pricing (as of mid-2025):
# Input:  $0.150 per 1M tokens
# Output: $0.600 per 1M tokens
INPUT_COST_PER_TOKEN  = 0.150 / 1_000_000
OUTPUT_COST_PER_TOKEN = 0.600 / 1_000_000

print(f"Classifying {len(sampled)} tweets with GPT-4o-mini...")
print("(This will take 1-3 minutes — we're rate-limiting to be safe)\n")

for i, row in sampled.iterrows():
    tweet = row["tweet_text"]
    t0    = time.time()

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Tweet: {tweet}"},
            ],
            max_tokens=20,       # labels are short — no need for more
            temperature=0,       # deterministic output for benchmarking
        )

        latency    = time.time() - t0
        raw_label  = response.choices[0].message.content.strip().lower().replace(" ", "_")

        # Cost tracking
        in_tokens  = response.usage.prompt_tokens
        out_tokens = response.usage.completion_tokens
        cost       = (in_tokens * INPUT_COST_PER_TOKEN) + (out_tokens * OUTPUT_COST_PER_TOKEN)

        # Map GPT output to our label set — handle slight variations
        if raw_label in label2id:
            pred_id = label2id[raw_label]
        else:
            # GPT occasionally returns a close but not exact match
            # Find the closest label by checking if the output is a substring
            matched = [l for l in label2id if raw_label in l or l in raw_label]
            if matched:
                pred_id = label2id[matched[0]]
            else:
                # Fallback to most common class if completely unrecognised
                pred_id = label2id["other_relevant_information"]
                failed_tweets += 1

        gpt_preds.append(pred_id)
        gpt_latencies.append(latency)
        gpt_costs.append(cost)

    except Exception as e:
        print(f"  API error on tweet {i}: {e}")
        gpt_preds.append(label2id["other_relevant_information"])
        gpt_latencies.append(0)
        gpt_costs.append(0)
        failed_tweets += 1

    # Progress update every 20 tweets
    if (len(gpt_preds)) % 20 == 0:
        so_far      = len(gpt_preds)
        cost_so_far = sum(gpt_costs)
        print(f"  {so_far}/{len(sampled)} tweets | cost so far: ${cost_so_far:.4f}")

    # Small delay to avoid hitting rate limits
    time.sleep(0.1)

gpt_labels      = sampled["label_id"].astype(int).tolist()
gpt_f1          = f1_score(gpt_labels, gpt_preds, average="macro")
gpt_avg_latency = np.mean(gpt_latencies)
gpt_total_cost  = sum(gpt_costs)
gpt_cost_per_1k = (gpt_total_cost / len(sampled)) * 1000

print(f"\n  Macro-F1         : {gpt_f1:.4f}")
print(f"  Avg latency      : {gpt_avg_latency*1000:.0f}ms per tweet")
print(f"  Total cost       : ${gpt_total_cost:.4f} for {len(sampled)} tweets")
print(f"  Cost per 1k tweets: ${gpt_cost_per_1k:.4f}")
print(f"  Failed/fallback  : {failed_tweets} tweets\n")

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# PART 3: Head-to-head comparison
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

print("=" * 60)
print("HEAD-TO-HEAD COMPARISON")
print("=" * 60)

bert_cost_per_1k = 0.0   # self-hosted, ~$0 marginal cost

print(f"\n{'Metric':<25} {'DistilBERT':>15} {'GPT-4o-mini':>15}")
print("-" * 55)
print(f"{'Macro-F1':<25} {bert_f1:>15.4f} {gpt_f1:>15.4f}")
print(f"{'Avg latency (ms)':<25} {bert_avg_latency*1000:>15.1f} {gpt_avg_latency*1000:>15.1f}")
print(f"{'Cost per 1k tweets':<25} {'$0.00':>15} ${gpt_cost_per_1k:>14.4f}")
print(f"{'Params / size':<25} {'66M / ~250MB':>15} {'API / unknown':>15}")

f1_diff   = gpt_f1 - bert_f1
latency_x = gpt_avg_latency / bert_avg_latency if bert_avg_latency > 0 else 0

print(f"\nKey findings:")
if f1_diff > 0.02:
    print(f"  GPT-4o-mini is more accurate by {f1_diff:.3f} F1 points")
elif f1_diff < -0.02:
    print(f"  DistilBERT is more accurate by {abs(f1_diff):.3f} F1 points")
else:
    print(f"  Accuracy is comparable (difference: {f1_diff:+.3f} F1 points)")

print(f"  GPT-4o-mini is {latency_x:.0f}x slower per tweet")
print(f"  GPT-4o-mini costs ${gpt_cost_per_1k:.4f} per 1,000 tweets vs $0.00 for DistilBERT")

if abs(f1_diff) < 0.05:
    print(f"\n  Engineering decision: DistilBERT is the right choice for production.")
    print(f"  Comparable accuracy, {latency_x:.0f}x faster, and zero marginal cost at scale.")
elif f1_diff > 0.05:
    print(f"\n  GPT-4o-mini is meaningfully more accurate — worth the cost if budget allows.")
    print(f"  For high-stakes classifications, the accuracy gain may justify the cost.")

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# PART 4: Per-class comparison
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

bert_report = classification_report(bert_labels, bert_preds, target_names=target_names, output_dict=True)
gpt_report  = classification_report(gpt_labels,  gpt_preds,  target_names=target_names, output_dict=True)

print(f"\n{'Class':<45} {'BERT F1':>8} {'GPT F1':>8} {'Winner':>8}")
print("-" * 72)
for name in target_names:
    bf1 = bert_report.get(name, {}).get("f1-score", 0)
    gf1 = gpt_report.get(name,  {}).get("f1-score", 0)
    winner = "GPT" if gf1 > bf1 + 0.02 else ("BERT" if bf1 > gf1 + 0.02 else "tie")
    print(f"  {name:<43} {bf1:>8.3f} {gf1:>8.3f} {winner:>8}")

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# PART 5: Save results + charts
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

results = {
    "sample_size": len(sampled),
    "distilbert": {
        "macro_f1":          round(bert_f1, 4),
        "avg_latency_ms":    round(bert_avg_latency * 1000, 2),
        "cost_per_1k_tweets": 0.0,
        "per_class":         {n: round(bert_report.get(n, {}).get("f1-score", 0), 4) for n in target_names},
    },
    "gpt4o_mini": {
        "macro_f1":           round(gpt_f1, 4),
        "avg_latency_ms":     round(gpt_avg_latency * 1000, 2),
        "cost_per_1k_tweets": round(gpt_cost_per_1k, 4),
        "total_cost_usd":     round(gpt_total_cost, 4),
        "failed_tweets":      failed_tweets,
        "per_class":          {n: round(gpt_report.get(n, {}).get("f1-score", 0), 4) for n in target_names},
    },
    "engineering_decision": "distilbert" if abs(f1_diff) < 0.05 or bert_f1 > gpt_f1 else "gpt4o_mini",
}

out_path = os.path.join(OUT_DIR, "gpt_comparison_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved comparison results to {out_path}")

# Charts
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Chart 1: F1 comparison
models = ["DistilBERT\n(fine-tuned)", "GPT-4o-mini\n(prompted)"]
f1s    = [bert_f1, gpt_f1]
colors = ["#2980b9", "#e67e22"]
bars   = axes[0].bar(models, f1s, color=colors, width=0.4)
axes[0].set_ylim(0, 1.0)
axes[0].set_ylabel("Macro-F1")
axes[0].set_title("Accuracy (Macro-F1)")
for bar, val in zip(bars, f1s):
    axes[0].text(bar.get_x() + bar.get_width()/2, val + 0.01, f"{val:.4f}", ha="center", fontweight="bold")

# Chart 2: Latency comparison
latencies = [bert_avg_latency * 1000, gpt_avg_latency * 1000]
bars2     = axes[1].bar(models, latencies, color=colors, width=0.4)
axes[1].set_ylabel("Milliseconds per tweet")
axes[1].set_title("Latency (lower = better)")
for bar, val in zip(bars2, latencies):
    axes[1].text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.0f}ms", ha="center", fontweight="bold")

# Chart 3: Per-class F1 comparison
x          = np.arange(len(target_names))
width      = 0.35
bert_f1s   = [bert_report.get(n, {}).get("f1-score", 0) for n in target_names]
gpt_f1s    = [gpt_report.get(n,  {}).get("f1-score", 0) for n in target_names]
short_names = [n.replace("_", "\n")[:20] for n in target_names]
axes[2].barh(x + width/2, bert_f1s, width, label="DistilBERT", color="#2980b9", alpha=0.8)
axes[2].barh(x - width/2, gpt_f1s,  width, label="GPT-4o-mini", color="#e67e22", alpha=0.8)
axes[2].set_yticks(x)
axes[2].set_yticklabels(short_names, fontsize=7)
axes[2].set_xlim(0, 1.0)
axes[2].set_xlabel("F1 Score")
axes[2].set_title("Per-Class F1 Comparison")
axes[2].legend(fontsize=8)
axes[2].axvline(x=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

fig.suptitle(
    f"DistilBERT vs GPT-4o-mini  |  Sample: {len(sampled)} tweets  |  "
    f"BERT F1: {bert_f1:.4f}  |  GPT F1: {gpt_f1:.4f}  |  "
    f"GPT cost: ${gpt_total_cost:.4f}",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
chart_path = os.path.join(OUT_DIR, "gpt_comparison_charts.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
print(f"Saved comparison charts to {chart_path}")

print("\n" + "=" * 60)
print("WEEK 3 COMPLETE")
print("=" * 60)
print(f"  DistilBERT macro-F1 : {bert_f1:.4f}")
print(f"  GPT-4o-mini macro-F1: {gpt_f1:.4f}")
print(f"  Total GPT cost      : ${gpt_total_cost:.4f}")
print(f"\nNext: Week 4 — FastAPI backend + PostgreSQL + Redis")