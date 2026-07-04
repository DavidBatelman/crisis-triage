"""
backend/scripts/seed_db.py

Pre-classifies all HumAID tweets and loads them into PostgreSQL.
Also loads your eval stats from Weeks 2 and 3 into the eval_stats table.

You run this ONCE before starting the server.
After this, the database is fully populated and the API is ready.

Run from the crisis-triage root:
  python backend/scripts/seed_db.py

Takes about 5-10 minutes on MPS (batched inference on 76k tweets).
"""

import json
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))
load_dotenv(os.path.join(ROOT, ".env"))

from app.database import engine, SessionLocal
from app.models import Base, Report, Incident, EvalStat
from app.classifier import classifier

# ── 1. Create tables ───────────────────────────────────────────────────────────
print("Creating database tables...")
Base.metadata.create_all(bind=engine)
print("Tables ready.\n")

db = SessionLocal()

# ── 2. Check if already seeded ─────────────────────────────────────────────────
existing = db.query(Report).count()
if existing > 0:
    print(f"Database already has {existing:,} reports.")
    ans = input("Re-seed? This will delete all existing data. (y/N): ")
    if ans.lower() != "y":
        print("Skipping seed.")
        db.close()
        sys.exit(0)
    # Clear existing data
    db.query(Report).delete()
    db.query(Incident).delete()
    db.query(EvalStat).delete()
    db.commit()
    print("Cleared existing data.\n")

# ── 3. Load all splits ─────────────────────────────────────────────────────────
print("Loading HumAID CSVs...")
dfs = []
for split in ["train", "val", "test"]:
    path = os.path.join(ROOT, "data", "raw", f"{split}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path).dropna(subset=["tweet_text"])
        df["split"] = split
        dfs.append(df)
        print(f"  {split}: {len(df):,} tweets")

all_df = pd.concat(dfs, ignore_index=True)
print(f"  Total: {len(all_df):,} tweets\n")

# ── 4. Batch classify all tweets ───────────────────────────────────────────────
print("Running DistilBERT inference (batched)...")
print("This takes 5-10 minutes on MPS. Grab a coffee.\n")

texts      = all_df["tweet_text"].tolist()
batch_size = 64
results    = []
start      = time.time()

for i in range(0, len(texts), batch_size):
    batch   = texts[i : i + batch_size]
    preds   = classifier.classify_batch(batch, batch_size=batch_size)
    results.extend(preds)

    if (i // batch_size + 1) % 20 == 0:
        done    = min(i + batch_size, len(texts))
        elapsed = time.time() - start
        rate    = done / elapsed
        eta     = (len(texts) - done) / rate
        print(f"  {done:>6,}/{len(texts):,} tweets | {rate:.0f} tweets/s | ETA: {eta:.0f}s")

print(f"\nInference complete in {time.time()-start:.0f}s\n")

# ── 5. Insert reports into database ───────────────────────────────────────────
print("Inserting reports into PostgreSQL...")
BATCH_INSERT = 500
inserted     = 0

for i in range(0, len(all_df), BATCH_INSERT):
    chunk    = all_df.iloc[i : i + BATCH_INSERT]
    chunk_r  = results[i : i + BATCH_INSERT]

    reports = []
    for (_, row), pred in zip(chunk.iterrows(), chunk_r):
        true_label = row.get("class_label", None)
        reports.append(Report(
            tweet_text      = row["tweet_text"],
            predicted_label = pred["label"],
            true_label      = true_label if pd.notna(true_label) else None,
            confidence      = pred["confidence"],
            all_probs       = pred["all_probs"],
            source          = f"humaid_{row.get('split', 'unknown')}",
        ))

    db.bulk_save_objects(reports)
    db.commit()
    inserted += len(reports)

    if inserted % 10000 == 0:
        print(f"  Inserted {inserted:,}/{len(all_df):,} reports...")

print(f"  Done — {inserted:,} reports inserted.\n")

# ── 6. Load eval stats from Week 2 and Week 3 JSON files ──────────────────────
print("Loading eval stats...")

eval_files = {
    "distilbert":  os.path.join(ROOT, "ml", "models", "test_eval_results.json"),
    "gpt4o_mini":  os.path.join(ROOT, "ml", "models", "gpt_comparison_results.json"),
}

for model_name, path in eval_files.items():
    if not os.path.exists(path):
        print(f"  Skipping {model_name} — {path} not found")
        continue

    with open(path) as f:
        data = json.load(f)

    if model_name == "distilbert":
        per_class = {
            k: v["f1-score"]
            for k, v in data.get("classification_report", {}).items()
            if isinstance(v, dict) and "f1-score" in v
        }
        stat = EvalStat(
            model_name     = "DistilBERT (fine-tuned)",
            macro_f1       = data.get("test_macro_f1"),
            accuracy       = data.get("accuracy"),
            ece            = data.get("calibration_ece"),
            avg_latency_ms = None,
            cost_per_1k    = 0.0,
            per_class_f1   = per_class,
        )
    else:
        bert_data = data.get("distilbert", {})
        gpt_data  = data.get("gpt4o_mini", {})
        # Update distilbert latency from comparison file
        existing_bert = db.query(EvalStat).filter(
            EvalStat.model_name == "DistilBERT (fine-tuned)"
        ).first()
        if existing_bert:
            existing_bert.avg_latency_ms = bert_data.get("avg_latency_ms")
            db.commit()

        stat = EvalStat(
            model_name     = "GPT-4o-mini (prompted)",
            macro_f1       = gpt_data.get("macro_f1"),
            accuracy       = None,
            ece            = None,
            avg_latency_ms = gpt_data.get("avg_latency_ms"),
            cost_per_1k    = gpt_data.get("cost_per_1k_tweets"),
            per_class_f1   = gpt_data.get("per_class", {}),
        )

    db.add(stat)
    db.commit()
    print(f"  Loaded stats for {model_name}")

# ── 7. Push report IDs to Redis feed queue ────────────────────────────────────
print("\nPushing report IDs to Redis feed queue...")
try:
    import asyncio
    from app.redis_feed import push_to_queue

    all_report_ids = [r.id for r in db.query(Report.id).all()]
    asyncio.run(push_to_queue(all_report_ids))
    print(f"  Pushed {len(all_report_ids):,} IDs to Redis queue.")
except Exception as e:
    print(f"  Redis push failed (is Redis running?): {e}")
    print("  Start Redis first: docker run -d -p 6379:6379 redis:alpine")

db.close()

print("\n" + "=" * 55)
print("SEED COMPLETE")
print("=" * 55)
print(f"  Reports in DB : {inserted:,}")
print(f"\nNext: start the API server:")
print(f"  cd backend && uvicorn app.main:app --reload --port 8000")