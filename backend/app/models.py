"""
backend/app/models.py

SQLAlchemy table definitions — these become your PostgreSQL tables.

Three tables:
  Report   — a single incoming tweet/message, with its classification
  Incident — a cluster of related reports (e.g. 50 tweets about same bridge)
  EvalStat — stores your model performance metrics for the dashboard

Why separate Report and Incident?
  In a real disaster, hundreds of tweets describe the same event.
  Reports are raw inputs. Incidents are the deduplicated, actionable view
  a dispatcher actually looks at. The clustering logic (Week 5) links them.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Float, Boolean,
    DateTime, Text, ForeignKey, JSON
)
from sqlalchemy.orm import relationship
from .database import Base


def utcnow():
    return datetime.now(timezone.utc)


class Report(Base):
    __tablename__ = "reports"

    id              = Column(Integer, primary_key=True, index=True)
    tweet_text      = Column(Text, nullable=False)

    # Classification output from DistilBERT
    predicted_label = Column(String(100), nullable=True)
    true_label      = Column(String(100), nullable=True)   # from HumAID ground truth
    confidence      = Column(Float, nullable=True)          # softmax probability of top class
    all_probs       = Column(JSON, nullable=True)           # full probability distribution

    # Geo extraction output (Week 6)
    location_text   = Column(String(255), nullable=True)    # raw extracted location string
    latitude        = Column(Float, nullable=True)
    longitude       = Column(Float, nullable=True)

    # Metadata
    disaster_type   = Column(String(100), nullable=True)    # earthquake, flood, etc.
    source          = Column(String(50), default="humaid_replay")
    is_processed    = Column(Boolean, default=False)
    created_at      = Column(DateTime(timezone=True), default=utcnow)

    # Link to incident cluster (set by clustering step in Week 5)
    incident_id     = Column(Integer, ForeignKey("incidents.id"), nullable=True)
    incident        = relationship("Incident", back_populates="reports")


class Incident(Base):
    __tablename__ = "incidents"

    id              = Column(Integer, primary_key=True, index=True)

    # Summarised from the cluster of reports
    title           = Column(String(255), nullable=True)
    dominant_label  = Column(String(100), nullable=True)   # most common label in cluster
    severity_score  = Column(Float, default=0.0)            # 0-1, based on report count + labels
    report_count    = Column(Integer, default=1)

    # Location (from best-confidence geo extraction in the cluster)
    location_text   = Column(String(255), nullable=True)
    latitude        = Column(Float, nullable=True)
    longitude       = Column(Float, nullable=True)

    # Status — dispatcher workflow
    status          = Column(String(50), default="open")    # open, acknowledged, resolved
    priority        = Column(String(20), default="medium")  # low, medium, high, critical

    disaster_type   = Column(String(100), nullable=True)
    created_at      = Column(DateTime(timezone=True), default=utcnow)
    updated_at      = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    reports         = relationship("Report", back_populates="incident")


class EvalStat(Base):
    """
    Stores model performance metrics.
    The frontend eval dashboard page reads from this table.
    Populated once by the seed script, updatable later.
    """
    __tablename__ = "eval_stats"

    id              = Column(Integer, primary_key=True, index=True)
    model_name      = Column(String(100), nullable=False)   # "distilbert" or "gpt4o_mini"
    macro_f1        = Column(Float, nullable=True)
    accuracy        = Column(Float, nullable=True)
    ece             = Column(Float, nullable=True)           # calibration error
    avg_latency_ms  = Column(Float, nullable=True)
    cost_per_1k     = Column(Float, nullable=True)
    per_class_f1    = Column(JSON, nullable=True)           # {class_name: f1_score}
    created_at      = Column(DateTime(timezone=True), default=utcnow)