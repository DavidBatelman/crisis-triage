"""
backend/app/main.py

FastAPI application entry point.

Startup sequence:
  1. Create database tables (if they don't exist)
  2. Load the DistilBERT classifier into memory
  3. Start the Redis feed broadcaster as a background task
  4. Register API routers

Run with:
  uvicorn app.main:app --reload --port 8000
  (from inside the backend/ folder)
"""

import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from .database import engine, SessionLocal
from .models import Base, Report
from . import classifier as clf_module   # triggers model load on import
from .redis_feed import run_broadcaster
from .routers import incidents, feed

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on startup and shutdown.
    asynccontextmanager pattern is the modern FastAPI way (replaces @app.on_event).
    """
    # ── Startup ────────────────────────────────────────────────────────────────
    print("[startup] Creating database tables...")
    Base.metadata.create_all(bind=engine)
    print("[startup] Tables ready.")

    # Fetch all report IDs for the feed broadcaster
    # (so it can loop when the queue empties)
    db = SessionLocal()
    try:
        report_ids = [r.id for r in db.query(Report.id).all()]
        print(f"[startup] {len(report_ids)} reports available for feed.")
    finally:
        db.close()

    # Start the Redis broadcaster as a background task
    if report_ids:
        task = asyncio.create_task(
            run_broadcaster(SessionLocal, report_ids)
        )
        print("[startup] Feed broadcaster started.")
    else:
        task = None
        print("[startup] No reports in DB yet — run scripts/seed_db.py first.")

    yield  # server is running here

    # ── Shutdown ───────────────────────────────────────────────────────────────
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    print("[shutdown] Clean shutdown complete.")


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Crisis Triage API",
    description="AI-powered disaster response triage system",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allows the React frontend (localhost:3000 in dev, Vercel in prod)
# to make requests to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        os.getenv("FRONTEND_URL", "https://crisis-triage.vercel.app"),
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(incidents.router)
app.include_router(feed.router)


@app.get("/health")
def health_check():
    """Simple health check — used by Render/Railway to verify the server is up."""
    return {
        "status":    "ok",
        "model":     "distilbert-humaid",
        "version":   "1.0.0",
    }