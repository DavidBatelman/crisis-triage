"""
backend/scripts/cluster_incidents.py

Groups similar reports into incidents using sentence-transformer embeddings
and cosine similarity clustering.

How it works:
  1. Load all classified reports from PostgreSQL
  2. Convert each tweet to a 384-dimensional embedding vector
     using sentence-transformers (all-MiniLM-L6-v2)
  3. Within each disaster label, find groups of similar tweets
     using cosine similarity threshold clustering
  4. Each group becomes one Incident in the database
  5. Severity score = f(report count, label urgency, avg confidence)

Why cluster within labels first?
  A tweet about "missing people" and a tweet about "infrastructure damage"
  are never the same incident even if they mention the same location.
  Clustering within labels first keeps incidents semantically clean.

Run from crisis-triage root:
  python backend/scripts/cluster_incidents.py

Takes about 5-10 minutes (embedding 76k tweets is the slow part).
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))
load_dotenv(os.path.join(ROOT, ".env"))

from app.database import SessionLocal
from app.models import Report, Incident
from sqlalchemy import text

# ── Config ─────────────────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.82   # tweets more similar than this get grouped together
                               # lower = more aggressive clustering (fewer, bigger incidents)
                               # higher = more conservative (more, smaller incidents)
MIN_CLUSTER_SIZE     = 2       # ignore singleton clusters (one tweet ≠ an incident)
MAX_CLUSTER_SIZE     = 200     # cap cluster size to avoid one mega-cluster
EMBED_BATCH_SIZE     = 256     # embedding batch size

# Urgency weights — used to calculate severity score
# Higher = more operationally critical for a dispatcher
LABEL_URGENCY = {
    "requests_or_urgent_needs":             1.0,
    "injured_or_dead_people":               0.95,
    "missing_or_found_people":              0.90,
    "displaced_people_and_evacuations":     0.75,
    "infrastructure_and_utility_damage":    0.70,
    "rescue_volunteering_or_donation_effort": 0.50,
    "caution_and_advice":                   0.45,
    "other_relevant_information":           0.30,
    "sympathy_and_support":                 0.20,
    "not_humanitarian":                     0.05,
}

PRIORITY_THRESHOLDS = {
    "critical": 0.85,
    "high":     0.65,
    "medium":   0.40,
    "low":      0.0,
}


def get_priority(severity: float) -> str:
    for priority, threshold in PRIORITY_THRESHOLDS.items():
        if severity >= threshold:
            return priority
    return "low"


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Computes pairwise cosine similarity for a matrix of embeddings.
    Cosine similarity measures the angle between two vectors — 1.0 means
    identical direction (very similar meaning), 0.0 means perpendicular (unrelated).
    """
    # Normalize rows to unit length
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-8, norms)   # avoid division by zero
    normalized = embeddings / norms
    return normalized @ normalized.T             # dot product of unit vectors = cosine sim


def greedy_cluster(similarity_matrix: np.ndarray, threshold: float, max_size: int):
    """
    Simple greedy clustering:
      - Start with the first unclustered tweet
      - Add any tweet that is similar enough to ALL members of the current cluster
      - When no more can be added, start a new cluster

    Why not k-means or HDBSCAN?
      Those require knowing k in advance or have hyperparameters that are
      hard to tune for variable-size disaster datasets. Greedy threshold
      clustering is interpretable, fast for our scale, and produces
      consistently-sized clusters.
    """
    n = len(similarity_matrix)
    assigned = [-1] * n
    cluster_id = 0

    for i in range(n):
        if assigned[i] != -1:
            continue

        # Start new cluster with tweet i
        cluster = [i]
        assigned[i] = cluster_id

        for j in range(i + 1, n):
            if assigned[j] != -1:
                continue
            if len(cluster) >= max_size:
                break

            # Check similarity to ALL current cluster members
            # (complete linkage — conservative, avoids chaining)
            sims = [similarity_matrix[j][k] for k in cluster]
            if min(sims) >= threshold:
                cluster.append(j)
                assigned[j] = cluster_id

        cluster_id += 1

    return assigned


print("=" * 60)
print("Week 5 — Incident Clustering")
print("=" * 60)

# ── 1. Load reports from database ─────────────────────────────────────────────
print("\nLoading reports from database...")
db = SessionLocal()

# Clear existing incidents so we can re-cluster cleanly
existing = db.query(Incident).count()
if existing > 0:
    print(f"  Clearing {existing:,} existing incidents...")
    db.query(Report).update({"incident_id": None})
    db.query(Incident).delete()
    db.commit()

# Only cluster reports that have a meaningful humanitarian label
# Skip not_humanitarian — they don't form meaningful incidents
reports = (
    db.query(Report)
    .filter(Report.predicted_label != "not_humanitarian")
    .filter(Report.confidence >= 0.6)   # only confident predictions
    .all()
)

print(f"  Loaded {len(reports):,} reports for clustering")
print(f"  (excluded not_humanitarian and low-confidence predictions)\n")

# ── 2. Load sentence-transformer model ────────────────────────────────────────
print("Loading sentence-transformer model...")
print("(Downloads ~90MB on first run, cached after that)\n")

from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.\n")

# ── 3. Generate embeddings for all reports ────────────────────────────────────
print(f"Generating embeddings for {len(reports):,} tweets...")
print("(This is the slow part — ~5 minutes on MPS)\n")

texts     = [r.tweet_text for r in reports]
report_ids = [r.id for r in reports]
labels    = [r.predicted_label for r in reports]

start = time.time()
embeddings = embedder.encode(
    texts,
    batch_size=EMBED_BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,   # pre-normalize for faster cosine similarity
    device="mps" if __import__("torch").backends.mps.is_available() else "cpu",
)
print(f"\nEmbeddings complete in {time.time()-start:.0f}s")
print(f"Embedding shape: {embeddings.shape}  ({embeddings.shape[1]}-dim vectors)\n")

# ── 4. Cluster within each label ──────────────────────────────────────────────
print("Clustering reports into incidents...")
print(f"  Similarity threshold : {SIMILARITY_THRESHOLD}")
print(f"  Min cluster size     : {MIN_CLUSTER_SIZE}")
print(f"  Max cluster size     : {MAX_CLUSTER_SIZE}\n")

# Group indices by label
label_groups = {}
for idx, label in enumerate(labels):
    label_groups.setdefault(label, []).append(idx)

all_incidents = []   # list of (report_indices, label, cluster_assignments)
total_clustered = 0

for label, indices in sorted(label_groups.items()):
    label_embeddings = embeddings[indices]
    urgency          = LABEL_URGENCY.get(label, 0.3)

    # For large label groups, process in windows to keep memory manageable
    # (computing a full NxN similarity matrix for 14k tweets would be ~1.5GB)
    WINDOW = 2000
    windows = [indices[i:i+WINDOW] for i in range(0, len(indices), WINDOW)]

    label_incidents = 0
    for window_indices in windows:
        window_embeddings = embeddings[window_indices]

        # Only compute similarity matrix if window is small enough
        if len(window_indices) > 1500:
            # For large windows, use a simplified approach:
            # sample anchor tweets and assign others to nearest anchor
            n_anchors = min(150, len(window_indices) // 10)
            anchor_idx = np.random.choice(len(window_indices), n_anchors, replace=False)
            anchor_embeddings = window_embeddings[anchor_idx]

            # Similarity of every tweet to every anchor
            sim_to_anchors = window_embeddings @ anchor_embeddings.T
            best_anchor    = sim_to_anchors.argmax(axis=1)
            best_sim       = sim_to_anchors.max(axis=1)

            # Group by anchor if similarity is high enough
            clusters = {}
            for i, (anchor, sim) in enumerate(zip(best_anchor, best_sim)):
                if sim >= SIMILARITY_THRESHOLD:
                    clusters.setdefault(int(anchor), []).append(window_indices[i])
                # Low similarity tweets form their own singleton (filtered out later)

            cluster_list = list(clusters.values())
        else:
            sim_matrix       = cosine_similarity_matrix(window_embeddings)
            cluster_labels   = greedy_cluster(sim_matrix, SIMILARITY_THRESHOLD, MAX_CLUSTER_SIZE)
            unique_clusters  = set(cluster_labels)
            cluster_list     = [
                [window_indices[i] for i, c in enumerate(cluster_labels) if c == cid]
                for cid in unique_clusters
            ]

        # Filter to clusters meeting minimum size
        for cluster in cluster_list:
            if len(cluster) < MIN_CLUSTER_SIZE:
                continue

            cluster_reports  = [reports[idx] for idx in cluster]
            cluster_texts    = [r.tweet_text for r in cluster_reports]
            avg_confidence   = float(np.mean([r.confidence for r in cluster_reports]))

            # Severity = urgency weight × log-scaled size × avg confidence
            # log scaling prevents huge clusters from dominating everything
            size_factor  = min(1.0, np.log1p(len(cluster)) / np.log1p(50))
            severity     = urgency * size_factor * avg_confidence

            # Generate a title from the most common words in the cluster
            all_words = " ".join(cluster_texts).lower().split()
            stopwords = {"rt", "the", "a", "an", "in", "of", "to", "and",
                        "is", "for", "on", "at", "by", "with", "this",
                        "that", "are", "was", "has", "have", "been", "from",
                        "http", "https", "co", "amp", "via", "our", "we",
                        "they", "it", "as", "be", "or", "but", "not", "you"}
            word_counts = {}
            for w in all_words:
                w = w.strip(".,!?:;\"'#@")
                if len(w) > 3 and w not in stopwords:
                    word_counts[w] = word_counts.get(w, 0) + 1
            top_words = sorted(word_counts, key=word_counts.get, reverse=True)[:4]
            title = " ".join(top_words).title() if top_words else label.replace("_", " ").title()

            all_incidents.append({
                "report_indices": cluster,
                "label":          label,
                "title":          title,
                "severity":       severity,
                "report_count":   len(cluster),
                "avg_confidence": avg_confidence,
                "priority":       get_priority(severity),
            })
            label_incidents += 1
            total_clustered += len(cluster)

    print(f"  {label:<45} {len(indices):>6,} reports → {label_incidents:>4} incidents")

print(f"\n  Total: {len(all_incidents):,} incidents from {total_clustered:,} reports\n")

# ── 5. Save incidents to database ─────────────────────────────────────────────
print("Saving incidents to database...")

BATCH = 100
saved = 0

for i in range(0, len(all_incidents), BATCH):
    chunk = all_incidents[i : i + BATCH]

    for inc_data in chunk:
        incident = Incident(
            title          = inc_data["title"][:255],
            dominant_label = inc_data["label"],
            severity_score = float(round(inc_data["severity"], 4)),
            report_count   = inc_data["report_count"],
            priority       = inc_data["priority"],
            status         = "open",
        )
        db.add(incident)
        db.flush()   # get the incident ID before updating reports

        # Link all reports in this cluster to the incident
        report_ids_in_cluster = [reports[idx].id for idx in inc_data["report_indices"]]
        db.query(Report).filter(
            Report.id.in_(report_ids_in_cluster)
        ).update(
            {"incident_id": incident.id},
            synchronize_session=False
        )
        saved += 1

    db.commit()
    if (i // BATCH + 1) % 10 == 0:
        print(f"  Saved {saved:,}/{len(all_incidents):,} incidents...")

print(f"  Done — {saved:,} incidents saved.\n")

# ── 6. Summary stats ───────────────────────────────────────────────────────────
from sqlalchemy import func
total     = db.query(func.count(Incident.id)).scalar()
critical  = db.query(func.count(Incident.id)).filter(Incident.priority == "critical").scalar()
high      = db.query(func.count(Incident.id)).filter(Incident.priority == "high").scalar()
medium    = db.query(func.count(Incident.id)).filter(Incident.priority == "medium").scalar()
low       = db.query(func.count(Incident.id)).filter(Incident.priority == "low").scalar()
linked    = db.query(func.count(Report.id)).filter(Report.incident_id.isnot(None)).scalar()

print("=" * 60)
print("CLUSTERING COMPLETE")
print("=" * 60)
print(f"  Total incidents  : {total:,}")
print(f"  Critical         : {critical:,}")
print(f"  High             : {high:,}")
print(f"  Medium           : {medium:,}")
print(f"  Low              : {low:,}")
print(f"  Reports linked   : {linked:,} / {len(reports):,}")
print(f"\nCheck your API:")
print(f"  curl http://localhost:8000/api/stats")
print(f"  curl http://localhost:8000/api/incidents?limit=5")

db.close()