"""
backend/app/routers/feed.py — updated with pause/resume control
"""

import asyncio
import json
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from ..redis_feed import get_redis, FEED_CHANNEL, get_queue_length

router = APIRouter(prefix="/api/feed", tags=["feed"])

# Global pause state — shared across requests in the same process
_paused = False


@router.get("/stream")
async def stream_feed():
    async def event_generator():
        r = await get_redis()
        pubsub = r.pubsub()
        await pubsub.subscribe(FEED_CHANNEL)
        try:
            last_keepalive = asyncio.get_event_loop().time()
            async for message in pubsub.listen():
                if message["type"] == "message":
                    yield f"data: {message['data']}\n\n"
                now = asyncio.get_event_loop().time()
                if now - last_keepalive > 15:
                    yield ": keepalive\n\n"
                    last_keepalive = now
        except asyncio.CancelledError:
            await pubsub.unsubscribe(FEED_CHANNEL)
            await r.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


@router.get("/status")
async def feed_status():
    length = await get_queue_length()
    return {"queued_reports": length, "paused": _paused, "status": "running"}


@router.post("/pause")
async def pause_feed():
    global _paused
    _paused = True
    # Signal the broadcaster via Redis
    r = await get_redis()
    await r.set("feed:paused", "1")
    await r.aclose()
    return {"paused": True}


@router.post("/resume")
async def resume_feed():
    global _paused
    _paused = False
    r = await get_redis()
    await r.set("feed:paused", "0")
    await r.aclose()
    return {"paused": False}
