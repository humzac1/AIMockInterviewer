"""
AI Mock Interview — Web Server
==============================
FastAPI backend served on http://localhost:3000

Responsibilities:
  • Serve the frontend UI (static/index.html)
  • Handle resume PDF uploads  →  /api/upload-resume
  • Create LiveKit rooms + participant tokens  →  POST /api/create-session
  • Delete rooms on session stop  →  DELETE /api/session/{room}
  • List / read saved transcripts  →  /api/transcripts[/{filename}]
  • Spawn (and cleanly stop) the LiveKit agent worker subprocess

Usage:
    python server.py          # starts web server + agent worker together
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiofiles
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv(dotenv_path=".env.local")
load_dotenv()

LIVEKIT_URL        = os.getenv("LIVEKIT_URL", "")
LIVEKIT_API_KEY    = os.getenv("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "")

BASE_DIR        = Path(__file__).parent
UPLOADS_DIR     = BASE_DIR / "uploads"
TRANSCRIPTS_DIR = BASE_DIR / "Transcripts"
STATIC_DIR      = BASE_DIR / "static"

for d in (UPLOADS_DIR, TRANSCRIPTS_DIR, STATIC_DIR):
    d.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Agent worker lifecycle
# ---------------------------------------------------------------------------

_agent_proc: Optional[subprocess.Popen] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the LiveKit agent worker on server startup; stop it on shutdown."""
    global _agent_proc

    print("[server] Starting LiveKit agent worker …")
    _agent_proc = subprocess.Popen(
        [sys.executable, str(BASE_DIR / "main.py"), "start"],
        cwd=str(BASE_DIR),
        env=os.environ.copy(),
    )
    print(f"[server] Agent worker running  (pid {_agent_proc.pid})")

    yield  # ← server is live

    if _agent_proc and _agent_proc.poll() is None:
        _agent_proc.terminate()
        try:
            _agent_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _agent_proc.kill()
        print("[server] Agent worker stopped.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="AI Mock Interview", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index = STATIC_DIR / "index.html"
    async with aiofiles.open(str(index), encoding="utf-8") as f:
        return await f.read()


# ---------------------------------------------------------------------------
# Resume upload
# ---------------------------------------------------------------------------


@app.post("/api/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".pdf", ".txt"):
        raise HTTPException(status_code=400, detail="Only PDF or TXT files are accepted.")

    resume_id = f"resume_{uuid.uuid4().hex}{ext}"
    save_path  = UPLOADS_DIR / resume_id
    content    = await file.read()

    async with aiofiles.open(str(save_path), "wb") as f:
        await f.write(content)

    return {"resume_id": resume_id, "filename": file.filename}


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------


@app.post("/api/create-session")
async def create_session(request: Request):
    body = await request.json()

    # Resolve the resume path to pass as room metadata
    resume_id   = (body.get("resume_id") or "").strip()
    resume_path = ""

    if resume_id:
        candidate = UPLOADS_DIR / resume_id
        if candidate.exists():
            resume_path = str(candidate.resolve())

    if not resume_path:
        env_path = os.getenv("RESUME_PATH", "")
        if env_path:
            p = Path(env_path)
            if p.exists():
                resume_path = str(p.resolve())

    room_name    = f"interview-{uuid.uuid4().hex[:10]}"
    participant  = f"candidate-{uuid.uuid4().hex[:6]}"
    room_meta    = json.dumps({"resume_path": resume_path}) if resume_path else ""

    # Create room via LiveKit server API
    from livekit.api import (
        AccessToken,
        CreateRoomRequest,
        LiveKitAPI,
        VideoGrants,
    )

    try:
        async with LiveKitAPI(
            url=LIVEKIT_URL,
            api_key=LIVEKIT_API_KEY,
            api_secret=LIVEKIT_API_SECRET,
        ) as lk:
            await lk.room.create_room(
                CreateRoomRequest(
                    name=room_name,
                    metadata=room_meta,
                    empty_timeout=600,   # auto-close 10 min after last participant leaves
                    max_participants=10,
                )
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LiveKit room creation failed: {exc}")

    # Generate participant token (valid for 4 hours)
    from datetime import timedelta

    token = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(participant)
        .with_name("Candidate")
        .with_grants(
            VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
            )
        )
        .with_ttl(timedelta(hours=4))
        .to_jwt()
    )

    return {
        "room_name":            room_name,
        "token":                token,
        "livekit_url":          LIVEKIT_URL,
        "participant_identity": participant,
    }


@app.delete("/api/session/{room_name}")
async def stop_session(room_name: str):
    from livekit.api import DeleteRoomRequest, LiveKitAPI

    try:
        async with LiveKitAPI(
            url=LIVEKIT_URL,
            api_key=LIVEKIT_API_KEY,
            api_secret=LIVEKIT_API_SECRET,
        ) as lk:
            await lk.room.delete_room(DeleteRoomRequest(room=room_name))
    except Exception as exc:
        # Non-fatal — room may already be gone
        print(f"[server] delete_room warning: {exc}")

    return {"status": "stopped"}


# ---------------------------------------------------------------------------
# Transcript API
# ---------------------------------------------------------------------------


@app.get("/api/transcripts")
async def list_transcripts():
    files = sorted(
        TRANSCRIPTS_DIR.glob("*.txt"),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    return [
        {
            "filename": f.name,
            "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            "size":     f.stat().st_size,
        }
        for f in files
    ]


@app.get("/api/transcripts/{filename}")
async def get_transcript(filename: str):
    # Safety: strip any path separators so we can't escape the directory
    safe_name = Path(filename).name
    path = TRANSCRIPTS_DIR / safe_name

    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Transcript not found.")

    async with aiofiles.open(str(path), encoding="utf-8") as f:
        content = await f.read()

    return {"filename": safe_name, "content": content}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    print("[server] AI Mock Interview  →  http://localhost:3000")
    uvicorn.run(app, host="0.0.0.0", port=3000, log_level="info")
