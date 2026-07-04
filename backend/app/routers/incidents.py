"""
backend/app/routers/incidents.py

REST endpoints for incidents and reports.
These are what the React dashboard calls to populate the map,
priority queue, and incident detail views.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func, desc

from ..database import get_db
from ..models import Report, Incident, EvalStat
from ..schemas import (
    IncidentOut, IncidentWithReports, ReportOut,
    StatusUpdate, EvalStatOut, DashboardStats
)

router = APIRouter(prefix="/api", tags=["incidents"])


# ── Dashboard summary stats ────────────────────────────────────────────────────

@router.get("/stats", response_model=DashboardStats)
def get_dashboard_stats(db: Session = Depends(get_db)):
    """
    Returns the four header cards on the dashboard:
    total reports, total incidents, open incidents, critical incidents.
    """
    total_reports   = db.query(func.count(Report.id)).scalar()
    total_incidents = db.query(func.count(Incident.id)).scalar()
    open_incidents  = db.query(func.count(Incident.id)).filter(
        Incident.status == "open"
    ).scalar()
    critical_incidents = db.query(func.count(Incident.id)).filter(
        Incident.priority == "critical"
    ).scalar()

    avg_confidence = db.query(func.avg(Report.confidence)).filter(
        Report.confidence.isnot(None)
    ).scalar() or 0.0

    # Most common predicted label
    top_label_row = (
        db.query(Report.predicted_label, func.count(Report.id).label("cnt"))
        .filter(Report.predicted_label.isnot(None))
        .group_by(Report.predicted_label)
        .order_by(desc("cnt"))
        .first()
    )
    top_label = top_label_row[0] if top_label_row else "unknown"

    return DashboardStats(
        total_reports=total_reports,
        total_incidents=total_incidents,
        open_incidents=open_incidents,
        critical_incidents=critical_incidents,
        avg_confidence=round(float(avg_confidence), 3),
        top_label=top_label,
    )


# ── Incidents ──────────────────────────────────────────────────────────────────

@router.get("/incidents", response_model=List[IncidentOut])
def list_incidents(
    status:   Optional[str] = Query(None, description="Filter by status: open/acknowledged/resolved"),
    priority: Optional[str] = Query(None, description="Filter by priority: low/medium/high/critical"),
    label:    Optional[str] = Query(None, description="Filter by dominant label"),
    limit:    int           = Query(50, le=200),
    offset:   int           = Query(0),
    db:       Session       = Depends(get_db),
):
    """
    Returns the incident list for the priority queue panel.
    Sorted by severity score descending — highest priority first.
    """
    q = db.query(Incident)
    if status:
        q = q.filter(Incident.status == status)
    if priority:
        q = q.filter(Incident.priority == priority)
    if label:
        q = q.filter(Incident.dominant_label == label)

    return (
        q.order_by(desc(Incident.severity_score))
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/incidents/{incident_id}", response_model=IncidentWithReports)
def get_incident(incident_id: int, db: Session = Depends(get_db)):
    """
    Returns a single incident with all its associated reports.
    Called when a dispatcher clicks an incident on the map or priority queue.
    """
    incident = db.query(Incident).filter(Incident.id == incident_id).first()
    if not incident:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@router.patch("/incidents/{incident_id}/status", response_model=IncidentOut)
def update_incident_status(
    incident_id:   int,
    update:        StatusUpdate,
    db:            Session = Depends(get_db),
):
    """
    Dispatcher acknowledges or resolves an incident.
    This is the human-in-the-loop action — the AI surfaces, the human decides.
    """
    incident = db.query(Incident).filter(Incident.id == incident_id).first()
    if not incident:
        raise HTTPException(status_code=404, detail="Incident not found")

    incident.status = update.status
    if update.priority:
        incident.priority = update.priority

    db.commit()
    db.refresh(incident)
    return incident


# ── Reports ────────────────────────────────────────────────────────────────────

@router.get("/reports", response_model=List[ReportOut])
def list_reports(
    label:  Optional[str] = Query(None),
    limit:  int           = Query(50, le=500),
    offset: int           = Query(0),
    db:     Session       = Depends(get_db),
):
    """Returns recent classified reports — used by the live feed panel."""
    q = db.query(Report)
    if label:
        q = q.filter(Report.predicted_label == label)
    return (
        q.order_by(desc(Report.created_at))
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/reports/{report_id}", response_model=ReportOut)
def get_report(report_id: int, db: Session = Depends(get_db)):
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


# ── Map data ───────────────────────────────────────────────────────────────────

@router.get("/map/incidents")
def get_map_incidents(db: Session = Depends(get_db)):
    """
    Lightweight endpoint for the Leaflet map — only returns fields
    needed to render markers (no full report lists).
    """
    incidents = (
        db.query(Incident)
        .filter(
            Incident.latitude.isnot(None),
            Incident.longitude.isnot(None),
        )
        .order_by(desc(Incident.severity_score))
        .limit(200)
        .all()
    )
    return [
        {
            "id":             i.id,
            "title":          i.title,
            "dominant_label": i.dominant_label,
            "severity_score": i.severity_score,
            "priority":       i.priority,
            "status":         i.status,
            "report_count":   i.report_count,
            "latitude":       i.latitude,
            "longitude":      i.longitude,
            "location_text":  i.location_text,
        }
        for i in incidents
    ]


# ── Eval stats ─────────────────────────────────────────────────────────────────

@router.get("/eval", response_model=List[EvalStatOut])
def get_eval_stats(db: Session = Depends(get_db)):
    """
    Returns model performance metrics for the eval dashboard page.
    Populated once by the seed script from your Week 2 and Week 3 JSON files.
    """
    return db.query(EvalStat).all()