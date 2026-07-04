"""
backend/scripts/extract_locations.py

Week 6 — Geo Extraction

For each incident, extracts location mentions from its reports using
spaCy NER, geocodes the best candidate using Nominatim (OpenStreetMap),
and saves coordinates back to the incidents table.

Also updates individual reports with their extracted location text.

Run from crisis-triage root:
  python backend/scripts/extract_locations.py

Nominatim rate limit: 1 request/second (we respect this automatically).
Expect ~20-30 minutes for all incidents depending on geocoding success rate.
"""

import os
import sys
import time
import re
from collections import Counter

import requests
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))
load_dotenv(os.path.join(ROOT, ".env"))

from app.database import SessionLocal
from app.models import Report, Incident

# ── Nominatim config ───────────────────────────────────────────────────────────
# Nominatim is OpenStreetMap's free geocoding service.
# Rules: max 1 request/second, must set a User-Agent identifying your app.
NOMINATIM_URL       = "https://nominatim.openstreetmap.org/search"
NOMINATIM_HEADERS   = {"User-Agent": "CrisisTriageResearchPrototype/1.0"}
GEOCODE_DELAY       = 1.1    # seconds between requests (respects rate limit)
GEOCODE_TIMEOUT     = 5      # seconds before giving up on a request

# Cache geocoding results so we don't re-request the same location twice
geocode_cache: dict = {}


def geocode(location_text: str) -> tuple[float, float] | None:
    """
    Converts a location string to (latitude, longitude).
    Returns None if the location can't be found.
    Uses a local cache to avoid duplicate API calls.
    """
    if not location_text or len(location_text.strip()) < 3:
        return None

    key = location_text.lower().strip()
    if key in geocode_cache:
        return geocode_cache[key]

    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={
                "q":              location_text,
                "format":         "json",
                "limit":          1,
                "addressdetails": 0,
            },
            headers=NOMINATIM_HEADERS,
            timeout=GEOCODE_TIMEOUT,
        )
        time.sleep(GEOCODE_DELAY)   # always wait — even on errors

        if resp.status_code == 200 and resp.json():
            result = resp.json()[0]
            coords = (float(result["lat"]), float(result["lon"]))
            geocode_cache[key] = coords
            return coords

    except Exception as e:
        pass   # network error, timeout, etc — just return None

    geocode_cache[key] = None
    return None


# ── Load spaCy ─────────────────────────────────────────────────────────────────
print("Loading spaCy model...")
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    print("Loaded en_core_web_sm\n")
except OSError:
    print("Downloading spaCy model...")
    os.system("python -m spacy download en_core_web_sm")
    import spacy
    nlp = spacy.load("en_core_web_sm")
    print("Downloaded and loaded en_core_web_sm\n")


def extract_locations(text: str) -> list[str]:
    """
    Uses spaCy NER to extract location mentions from a tweet.

    spaCy labels locations as GPE (geopolitical entity — countries, cities, states)
    or LOC (non-GPE locations — mountains, rivers, regions).

    Returns a list of location strings, deduplicated and cleaned.
    """
    # Clean tweet text first — remove URLs, @mentions, hashtags
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)   # keep hashtag text, remove #
    text = text.strip()

    if not text:
        return []

    doc = nlp(text)
    locations = []

    for ent in doc.ents:
        if ent.label_ in ("GPE", "LOC"):
            loc = ent.text.strip()
            # Filter out very short or clearly wrong extractions
            if len(loc) >= 3 and not loc.isdigit():
                locations.append(loc)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for loc in locations:
        if loc.lower() not in seen:
            seen.add(loc.lower())
            unique.append(loc)

    return unique


# ── Main extraction loop ───────────────────────────────────────────────────────
print("=" * 60)
print("Week 6 — Geo Extraction")
print("=" * 60)

db = SessionLocal()

# Load all incidents with their reports
incidents = db.query(Incident).all()
print(f"\nProcessing {len(incidents):,} incidents...")
print("(Geocoding ~1 request/second — this takes 20-40 minutes)")
print("(Safe to Ctrl+C and re-run — already-geocoded incidents are skipped)\n")

geocoded      = 0
already_done  = 0
no_location   = 0
failed        = 0

for i, incident in enumerate(incidents):

    # Skip if already geocoded
    if incident.latitude is not None:
        already_done += 1
        continue

    # Gather all tweet texts for this incident
    reports = db.query(Report).filter(
        Report.incident_id == incident.id
    ).all()

    if not reports:
        no_location += 1
        continue

    # Extract locations from every report in the cluster
    all_locations = []
    for report in reports:
        locs = extract_locations(report.tweet_text)
        all_locations.extend(locs)

        # Save location text back to the report too
        if locs and not report.location_text:
            report.location_text = locs[0]

    if not all_locations:
        no_location += 1
        continue

    # Pick the most frequently mentioned location in the cluster
    # Most common = most likely to be the actual event location
    location_counts = Counter(loc.lower() for loc in all_locations)
    best_location   = max(all_locations,
                         key=lambda l: location_counts[l.lower()])

    # Geocode it
    coords = geocode(best_location)

    if coords:
        incident.location_text = best_location
        incident.latitude      = coords[0]
        incident.longitude     = coords[1]
        geocoded += 1
    else:
        # Try the second most common location if the first failed
        if len(location_counts) > 1:
            second_best = sorted(all_locations,
                               key=lambda l: location_counts[l.lower()],
                               reverse=True)[1]
            coords2 = geocode(second_best)
            if coords2:
                incident.location_text = second_best
                incident.latitude      = coords2[0]
                incident.longitude     = coords2[1]
                geocoded += 1
            else:
                failed += 1
        else:
            failed += 1

    # Commit every 50 incidents so progress is saved if interrupted
    if (i + 1) % 50 == 0:
        db.commit()
        pct = (i + 1) / len(incidents) * 100
        print(f"  {i+1:>5}/{len(incidents):,} ({pct:.0f}%) | "
              f"geocoded: {geocoded} | no location: {no_location} | "
              f"cache size: {len(geocode_cache)}")

# Final commit
db.commit()

# ── Summary ────────────────────────────────────────────────────────────────────
from sqlalchemy import func
with_coords = db.query(func.count(Incident.id)).filter(
    Incident.latitude.isnot(None)
).scalar()

print(f"\n{'='*60}")
print("GEO EXTRACTION COMPLETE")
print(f"{'='*60}")
print(f"  Geocoded successfully : {geocoded:,}")
print(f"  Already done (skipped): {already_done:,}")
print(f"  No location found     : {no_location:,}")
print(f"  Geocoding failed      : {failed:,}")
print(f"  Total with coords     : {with_coords:,} / {len(incidents):,} incidents")
print(f"  Geocode cache hits    : saved ~{len(geocode_cache)} API calls")
print(f"\nCheck the map endpoint:")
print(f"  curl http://localhost:8000/api/map/incidents | python3 -m json.tool | head -40")

db.close()