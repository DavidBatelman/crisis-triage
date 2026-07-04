"""
backend/app/redis_feed.py
"""

import asyncio
import json
import os
import redis.asyncio as aioredis
from dotenv import load_dotenv

load_dotenv()

REDIS_URL      = os.getenv("REDIS_URL", "redis://localhost:6379")
FEED_QUEUE_KEY = "feed:queue"
FEED_CHANNEL   = "feed:live"
FEED_INTERVAL  = 0.1
PAUSED_KEY     = "feed:paused"


async def get_redis():
    return await aioredis.from_url(REDIS_URL, decode_responses=True)


async def push_to_queue(report_ids: list[int]):
    r = await get_redis()
    if report_ids:
        await r.rpush(FEED_QUEUE_KEY, *[str(rid) for rid in report_ids])
    await r.aclose()


async def get_queue_length() -> int:
    r = await get_redis()
    length = await r.llen(FEED_QUEUE_KEY)
    await r.aclose()
    return length


async def run_broadcaster(db_session_factory, report_ids_for_reset: list[int]):
    from .models import Report, Incident

    r = await get_redis()
    await r.set(PAUSED_KEY, "0")
    print(f"[feed] Broadcaster started. Interval: {FEED_INTERVAL}s")

    while True:
        try:
            paused = await r.get(PAUSED_KEY)
            if paused == "1":
                await asyncio.sleep(0.5)
                continue

            report_id_str = await r.lpop(FEED_QUEUE_KEY)

            if report_id_str is None:
                print("[feed] Queue empty, reloading...")
                if report_ids_for_reset:
                    await r.rpush(FEED_QUEUE_KEY,
                                  *[str(rid) for rid in report_ids_for_reset])
                await asyncio.sleep(FEED_INTERVAL)
                continue

            report_id = int(report_id_str)
            db = db_session_factory()
            try:
                report = db.query(Report).filter(Report.id == report_id).first()
                if report:
                    # Look up coordinates from the incident if the report
                    # doesn't have its own — this is the key fix
                    lat = report.latitude
                    lon = report.longitude
                    location_text = report.location_text

                    if (lat is None or lon is None) and report.incident_id:
                        incident = db.query(Incident).filter(
                            Incident.id == report.incident_id
                        ).first()
                        if incident and incident.latitude:
                            lat           = incident.latitude
                            lon           = incident.longitude
                            location_text = incident.location_text

                    payload = {
                        "id":              report.id,
                        "tweet_text":      report.tweet_text,
                        "predicted_label": report.predicted_label,
                        "true_label":      report.true_label,
                        "confidence":      report.confidence,
                        "location_text":   location_text,
                        "disaster_type":   report.disaster_type,
                        "incident_id":     report.incident_id,
                        "latitude":        lat,
                        "longitude":       lon,
                        "created_at":      report.created_at.isoformat()
                                           if report.created_at else None,
                    }
                    await r.publish(FEED_CHANNEL, json.dumps(payload))
            finally:
                db.close()

        except Exception as e:
            print(f"[feed] Broadcaster error: {e}")

        await asyncio.sleep(FEED_INTERVAL)
