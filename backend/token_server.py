"""
Token Server — GET /token
=========================
Lightweight aiohttp HTTP server that:
  1. Creates a LiveKit room (idempotent — safe to call multiple times).
  2. Dispatches the agent worker to that room via explicit agent dispatch.
  3. Issues a publish+subscribe LiveKit participant token for the frontend.

The React frontend calls this endpoint once on page load, then connects
directly to LiveKit via WebRTC using the returned token and URL.

Usage
-----
    cd backend
    python token_server.py          # runs on http://localhost:8000

Environment variables (from .env.local)
---------------------------------------
    LIVEKIT_URL        wss://...
    LIVEKIT_API_KEY    ...
    LIVEKIT_API_SECRET ...
    AGENT_NAME         mock-interviewer   (must match agent.py WorkerOptions.agent_name)
    ROOM_NAME          interview-room     (the room both the agent and frontend join)
    TOKEN_SERVER_PORT  8000               (default: 8000)
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv
from livekit.api import (
    AccessToken,
    CreateAgentDispatchRequest,
    CreateRoomRequest,
    DeleteAgentDispatchRequest,
    ListParticipantsRequest,
    LiveKitAPI,
    VideoGrants,
)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

_DIR = Path(__file__).parent
load_dotenv(dotenv_path=_DIR / ".env.local")
load_dotenv(dotenv_path=_DIR.parent / ".env.local")
load_dotenv(dotenv_path=_DIR.parent / ".env")

LIVEKIT_URL        = os.getenv("LIVEKIT_URL", "")
LIVEKIT_API_KEY    = os.getenv("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "")
ROOM_NAME          = os.getenv("ROOM_NAME", "interview-room")
AGENT_NAME         = os.getenv("AGENT_NAME", "mock-interviewer")
PORT               = int(os.getenv("TOKEN_SERVER_PORT", "8000"))

ALLOWED_ORIGIN = "http://localhost:3000"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [token-server] %(message)s")
logger = logging.getLogger("token-server")


# ---------------------------------------------------------------------------
# CORS middleware
# ---------------------------------------------------------------------------


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        return web.Response(
            status=204,
            headers={
                "Access-Control-Allow-Origin":  ALLOWED_ORIGIN,
                "Access-Control-Allow-Methods": "GET, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Max-Age":       "86400",
            },
        )
    response = await handler(request)
    response.headers["Access-Control-Allow-Origin"]  = ALLOWED_ORIGIN
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


# ---------------------------------------------------------------------------
# /token handler
# ---------------------------------------------------------------------------


async def handle_token(request: web.Request) -> web.Response:
    """
    Creates the interview room (idempotent), dispatches the agent worker,
    and returns a LiveKit participant token for the React frontend.

    The frontend uses this token to:
      • Join the LiveKit room
      • Publish its microphone (so the agent can hear the candidate)
      • Subscribe to the D-ID avatar's video + audio tracks
    """
    if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET or not LIVEKIT_URL:
        logger.error("LiveKit credentials missing — check .env.local")
        raise web.HTTPInternalServerError(reason="LiveKit credentials not configured")

    async with LiveKitAPI(
        url=LIVEKIT_URL,
        api_key=LIVEKIT_API_KEY,
        api_secret=LIVEKIT_API_SECRET,
    ) as lk:

        # 1. Create the room (returns existing room silently if it already exists)
        try:
            await lk.room.create_room(
                CreateRoomRequest(
                    name=ROOM_NAME,
                    empty_timeout=600,    # auto-close 10 min after everyone leaves
                    max_participants=10,
                )
            )
            logger.info(f"Room ensured: '{ROOM_NAME}'")
        except Exception as exc:
            logger.warning(f"create_room returned: {exc} (may already exist — continuing)")

        # 2. Dispatch the agent worker — but only if a live agent is not already
        #    present in the room.  We check actual room participants (kind=AGENT)
        #    rather than dispatch records, because dispatch records persist after
        #    a worker restart and would cause the new worker to never receive a job.
        #    Any stale dispatch records are cleaned up before issuing a fresh one.
        try:
            # ParticipantInfo.kind: 0=STANDARD, 1=INGRESS, 2=EGRESS, 3=SIP, 4=AGENT
            _AGENT_KIND = 4
            agent_live = False
            try:
                parts = await lk.room.list_participants(
                    ListParticipantsRequest(room=ROOM_NAME)
                )
                agent_live = any(p.kind == _AGENT_KIND for p in parts.participants)
            except Exception:
                # Room may not be fully active yet right after creation — treat as empty
                agent_live = False

            if agent_live:
                logger.info(
                    f"Live agent participant found in '{ROOM_NAME}' — skipping dispatch"
                )
            else:
                # Delete any stale dispatch records so the new worker gets the job
                try:
                    stale = await lk.agent_dispatch.list_dispatch(ROOM_NAME)
                    for d in stale:
                        try:
                            await lk.agent_dispatch.delete_dispatch(d.id, ROOM_NAME)
                            logger.info(f"Cleared stale dispatch {d.id}")
                        except Exception:
                            pass
                except Exception:
                    pass

                dispatch = await lk.agent_dispatch.create_dispatch(
                    CreateAgentDispatchRequest(
                        room=ROOM_NAME,
                        agent_name=AGENT_NAME,
                    )
                )
                logger.info(
                    f"Agent dispatched: agent_name='{AGENT_NAME}' "
                    f"room='{ROOM_NAME}' dispatch_id='{dispatch.id}'"
                )
        except Exception as exc:
            logger.warning(f"Agent dispatch warning: {exc}")

    # 3. Generate a participant token for the frontend
    token = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("frontend-candidate")
        .with_name("Candidate")
        .with_grants(
            VideoGrants(
                room_join=True,
                room=ROOM_NAME,
                can_publish=True,      # needs to publish microphone audio
                can_subscribe=True,    # needs to subscribe to avatar video+audio
                can_publish_data=True, # for any data channel messages
            )
        )
        .with_ttl(timedelta(hours=4))
        .to_jwt()
    )

    logger.info(f"Token issued for room='{ROOM_NAME}' identity='frontend-candidate'")
    return web.json_response({"token": token, "url": LIVEKIT_URL})


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "room": ROOM_NAME, "agent": AGENT_NAME})


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def make_app() -> web.Application:
    app = web.Application(middlewares=[cors_middleware])
    app.router.add_get("/token",  handle_token)
    app.router.add_get("/health", handle_health)
    return app


if __name__ == "__main__":
    logger.info(f"Token server  →  http://localhost:{PORT}")
    logger.info(f"Room: '{ROOM_NAME}'  |  Agent name: '{AGENT_NAME}'")
    logger.info(f"LiveKit URL: {LIVEKIT_URL}")
    logger.info(f"CORS origin: {ALLOWED_ORIGIN}")
    web.run_app(make_app(), host="0.0.0.0", port=PORT)
