# Crisis Triage — AI-Powered Disaster Response System

> **Research prototype** — demonstrates how AI could support humanitarian triage during disaster events. Built on real labeled crisis data. Not intended for operational use.

🔴 **[Live Demo](https://crisis-triage.vercel.app)** · 📄 **[Research Paper (HumAID)](https://ojs.aaai.org/index.php/ICWSM/article/view/18116)**

---

## What it does

During a disaster, thousands of social media reports arrive simultaneously. Responders can't read them all. This system:

1. **Classifies** incoming reports into 10 humanitarian categories (injured/dead, urgent needs, missing people, infrastructure damage, etc.) using a fine-tuned DistilBERT model
2. **Clusters** similar reports into incidents using semantic embeddings + cosine similarity — so 50 tweets about the same bridge collapse become one actionable incident
3. **Geocodes** incidents to real coordinates using spaCy NER + Nominatim
4. **Streams** classified reports to a dispatcher dashboard in real time via Redis pub/sub + Server-Sent Events
5. **Surfaces** incidents in a priority queue sorted by severity — the AI ranks, a human dispatcher decides

The dashboard simulates a live crisis feed by replaying 76,484 real tweets from the [HumAID dataset](https://crisisnlp.qcri.org/humaid_dataset.html) — collected during 19 actual disasters (2016–2019).

---

## Model Performance

Trained on 53,531 labeled tweets. Evaluated on a held-out test set of 15,160 tweets never seen during training.

| Metric | Value |
|---|---|
| Test Macro-F1 | **0.7495** |
| Accuracy | **76.54%** |
| Expected Calibration Error | **0.0624** |

### DistilBERT vs GPT-4o-mini (200-tweet benchmark)

| | DistilBERT (fine-tuned) | GPT-4o-mini (prompted) |
|---|---|---|
| Macro-F1 | **0.8004** | 0.6748 |
| Avg latency | **10ms/tweet** | 595ms/tweet |
| Cost per 1k tweets | **$0.00** | $0.026 |

Fine-tuning a small domain-specific model on labeled data outperforms prompting a large general model for this classification task — by 12.6 F1 points, at 59x the speed, and zero marginal cost at inference time.

### Per-class F1 (test set)

| Category | F1 |
|---|---|
| injured_or_dead_people | 0.928 |
| displaced_people_and_evacuations | 0.880 |
| rescue_volunteering_or_donation_effort | 0.856 |
| sympathy_and_support | 0.824 |
| infrastructure_and_utility_damage | 0.821 |
| missing_or_found_people | 0.767 |
| caution_and_advice | 0.705 |
| requests_or_urgent_needs | 0.579 |
| not_humanitarian | 0.618 |
| other_relevant_information | 0.515 |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    React Frontend                        │
│   Live Feed · Incident Map · Priority Queue · Eval      │
└──────────────────────┬──────────────────────────────────┘
                       │ SSE + REST
┌──────────────────────▼──────────────────────────────────┐
│                   FastAPI Backend                        │
│                                                          │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ DistilBERT  │  │ Redis Pub/Sub│  │   PostgreSQL  │  │
│  │ Classifier  │  │  Feed Queue  │  │  76k Reports  │  │
│  └─────────────┘  └──────────────┘  │  1.2k Incidents│  │
│                                      └───────────────┘  │
└─────────────────────────────────────────────────────────┘
```

**ML Pipeline:**
- Fine-tuned `distilbert-base-uncased` on HumAID (10 classes, class-weighted loss)
- `all-MiniLM-L6-v2` sentence embeddings for incident clustering
- Greedy cosine-similarity clustering (threshold: 0.82) within label groups
- spaCy NER (`en_core_web_sm`) for location extraction → Nominatim geocoding
- Calibration analysis (ECE: 0.0624) — model is slightly overconfident

**Key design decisions:**
- Human-in-the-loop: AI surfaces and ranks, dispatcher confirms/resolves
- Confidence scores always visible — dispatcher can calibrate trust
- Low-confidence predictions flagged rather than acted on silently
- Clearly labelled as a simulation — historical data, not operational

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 19 + TypeScript + Tailwind CSS v4 |
| Map | Leaflet + react-leaflet |
| Backend | FastAPI + Python |
| Database | PostgreSQL + SQLAlchemy |
| Cache/Queue | Redis (pub/sub + replay queue) |
| ML Model | DistilBERT (HuggingFace Transformers) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| NER | spaCy en_core_web_sm |
| Geocoding | Nominatim (OpenStreetMap) |
| Deployment | Vercel (frontend) + Render (backend) + Docker |

---

## Run Locally

**Prerequisites:** Python 3.11+, Node 18+, Docker Desktop

```bash
# 1. Clone
git clone https://github.com/yourusername/crisis-triage
cd crisis-triage

# 2. Python environment
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 3. Environment variables
cp .env.example .env
# Add your OPENAI_API_KEY (only needed to re-run gpt_compare.py)

# 4. Start PostgreSQL + Redis
docker-compose up postgres redis -d

# 5. Download data + train model
python ml/explore.py
python ml/train.py        # ~45 min on Apple Silicon

# 6. Run evals
python ml/eval.py
python ml/gpt_compare.py  # costs ~$0.01

# 7. Seed database
python backend/scripts/seed_db.py          # ~5 min
python backend/scripts/cluster_incidents.py # ~5 min
python backend/scripts/extract_locations.py # ~30 min

# 8. Start backend
cd backend && uvicorn app.main:app --reload --port 8000

# 9. Start frontend (new terminal)
cd frontend && npm install && npm run dev
```

Open http://localhost:5173

---

## Dataset

[HumAID](https://crisisnlp.qcri.org/humaid_dataset.html) — 76,484 human-annotated tweets from 19 major disasters (2016–2019). Collected and labeled by QCRI. Published under academic research terms.

```
@inproceedings{humaid2020,
  Author    = {Firoj Alam, Umair Qazi, Muhammad Imran, Ferda Ofli},
  Title     = {HumAID: Human-Annotated Disaster Incidents Data from Twitter},
  Booktitle = {ICWSM 2021}
}
```

---

## Limitations

- **Simulation only** — replays historical data, not connected to live sources
- **Domain-specific** — model trained on tweets; accuracy drops on formal reports (domain shift)
- **English only** — HumAID is English-language tweets
- **Not validated** with emergency management professionals
- Geocoding success rate: ~80% of incidents (Nominatim coverage varies by region)

---

## Author

**David Batelman** — Computer Science (Software Engineering), Toronto Metropolitan University  
[GitHub](https://github.com/yourusername) · [LinkedIn](https://linkedin.com/in/yourusername)
