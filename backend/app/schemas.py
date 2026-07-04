"""
backend/app/schemas.py

Pydantic schemas — define the shape of API request and response bodies.

Why Pydantic schemas separate from SQLAlchemy models?
  SQLAlchemy models = what's in the database
  Pydantic schemas  = what the API accepts and returns

  They're often similar but not identical. For example:
  - You never return all_probs (too verbose) or internal IDs in every response
  - The frontend needs fields calculated at request time (e.g. formatted dates)
  - Input validation (e.g. status must be one of open/acknowledged/resolved)
    happens in Pydantic, not in the database model
"""

from datetime import datetime
from typing import Optional, Dict, List
from pydantic import BaseModel, Field


# ── Report schemas ─────────────────────────────────────────────────────────────

class ReportBase(BaseModel):
    tweet_text:      str
    predicted_label: Optional[str]  = None
    true_label:      Optional[str]  = None
    confidence:      Optional[float] = None
    location_text:   Optional[str]  = None
    latitude:        Optional[float] = None
    longitude:       Optional[float] = None
    disaster_type:   Optional[str]  = None


class ReportCreate(ReportBase):
    """Used when creating a new report (POST body)"""
    pass


class ReportOut(ReportBase):
    """Returned by the API — includes DB-generated fields"""
    id:           int
    incident_id:  Optional[int] = None
    is_processed: bool
    created_at:   datetime

    model_config = {"from_attributes": True}


# ── Incident schemas ───────────────────────────────────────────────────────────

class IncidentBase(BaseModel):
    title:          Optional[str]   = None
    dominant_label: Optional[str]   = None
    severity_score: float           = 0.0
    report_count:   int             = 1
    location_text:  Optional[str]   = None
    latitude:       Optional[float] = None
    longitude:      Optional[float] = None
    status:         str             = "open"
    priority:       str             = "medium"
    disaster_type:  Optional[str]   = None


class IncidentOut(IncidentBase):
    id:         int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class IncidentWithReports(IncidentOut):
    """Detailed view — includes the reports in the cluster"""
    reports: List[ReportOut] = []


# ── Status update schema (PATCH /incidents/{id}/status) ───────────────────────

class StatusUpdate(BaseModel):
    status:   str = Field(..., pattern="^(open|acknowledged|resolved)$")
    priority: Optional[str] = Field(None, pattern="^(low|medium|high|critical)$")


# ── Feed schemas ───────────────────────────────────────────────────────────────

class FeedItem(BaseModel):
    """A single classified item coming off the Redis feed"""
    tweet_text:      str
    predicted_label: str
    confidence:      float
    disaster_type:   Optional[str] = None
    location_text:   Optional[str] = None
    created_at:      datetime


# ── Eval schemas ───────────────────────────────────────────────────────────────

class EvalStatOut(BaseModel):
    model_name:     str
    macro_f1:       Optional[float] = None
    accuracy:       Optional[float] = None
    ece:            Optional[float] = None
    avg_latency_ms: Optional[float] = None
    cost_per_1k:    Optional[float] = None
    per_class_f1:   Optional[Dict[str, float]] = None
    created_at:     datetime

    model_config = {"from_attributes": True}


# ── Stats summary (for dashboard header cards) ─────────────────────────────────

class DashboardStats(BaseModel):
    total_reports:      int
    total_incidents:    int
    open_incidents:     int
    critical_incidents: int
    avg_confidence:     float
    top_label:          str