"""
AI Mock Interview — LiveKit Agent with D-ID Avatar
===================================================
Two-stage mock interview (IntroAgent → ExperienceAgent) plus a D-ID lip-sync
avatar that drives the visual face of the interviewer.

Voice / logic architecture
--------------------------
  STT  → Deepgram Nova-2
  LLM  → OpenAI gpt-4o-mini
  TTS  → OpenAI TTS (alloy)
  Avatar → D-ID (lip-sync only — TTS audio is piped directly; D-ID does NOT
           use its own voice, LLM, or STT)

The D-ID AvatarSession.start() calls agent_session.output.replace_audio_tail()
internally, which routes the TTS audio frames through a LiveKit data stream to
the D-ID avatar.  D-ID re-publishes the lip-synced video + original audio back
into the room as the participant "d-id-avatar-agent".

Running
-------
    cd backend
    python agent.py dev --room interview-room
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    function_tool,
)
from livekit.agents.metrics import EOUMetrics, LLMMetrics, TTSMetrics
from livekit.plugins import cartesia, deepgram, openai, silero
from livekit.plugins.did import AvatarSession as DIDAvatarSession

# ---------------------------------------------------------------------------
# Environment — load backend/.env.local first, then project-root .env
# ---------------------------------------------------------------------------

_DIR = Path(__file__).parent
load_dotenv(dotenv_path=_DIR / ".env.local")           # backend/.env.local
load_dotenv(dotenv_path=_DIR.parent / ".env.local")    # root .env.local (fallback)
load_dotenv(dotenv_path=_DIR.parent / ".env")          # root .env (fallback)

logger = logging.getLogger("mock-interview")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

INTRO_TIMEOUT_SECS: int = int(os.getenv("INTRO_TIMEOUT_SECS", "90"))
LLM_MODEL: str          = os.getenv("LLM_MODEL", "gpt-4o-mini")
TTS_SPEED: float        = float(os.getenv("TTS_SPEED", "1.0"))
RESUME_PATH: str        = os.getenv("RESUME_PATH", str(_DIR.parent / "Resume.pdf"))

# Cartesia low-latency streaming TTS. Much faster time-to-first-audio than
# OpenAI TTS, which means D-ID starts lip-syncing sooner → shorter response lag.
# "George - Composed Consultant" — a professional male voice.
CARTESIA_VOICE: str = os.getenv("CARTESIA_VOICE", "4bc3cb8c-adb9-4bb8-b5d5-cbbef950b991")

DID_AGENT_ID: str = os.getenv("DID_AGENT_ID", "")
DID_ENABLED: bool = bool(DID_AGENT_ID and os.getenv("DID_API_KEY"))

# Agent name used for explicit LiveKit dispatch.
# Must match AGENT_NAME in token_server.py / .env.local.
AGENT_NAME: str = os.getenv("AGENT_NAME", "mock-interviewer")


# ---------------------------------------------------------------------------
# Resume loader
# ---------------------------------------------------------------------------


def load_resume(path: str) -> str:
    p = Path(path)
    if not p.exists():
        logger.warning(f"[resume] File not found: {path} — running without resume context")
        return ""

    if p.suffix.lower() == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(str(p))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            logger.info(f"[resume] Loaded PDF: {p.name} ({len(reader.pages)} pages, {len(text)} chars)")
            return text.strip()
        except ImportError:
            logger.error("[resume] pypdf not installed — skipping resume context")
            return ""
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")
        logger.info(f"[resume] Loaded text: {p.name} ({len(text)} chars)")
        return text.strip()


# ---------------------------------------------------------------------------
# Shared session state
# ---------------------------------------------------------------------------


@dataclass
class InterviewData:
    candidate_name: str = ""
    intro_summary: str = ""
    resume_text: str = ""
    intro_start_time: Optional[datetime] = None
    intro_end_time: Optional[datetime] = None
    handoff_reason: str = ""


# ---------------------------------------------------------------------------
# Helpers — data channel publishing
# ---------------------------------------------------------------------------


def _publish(ctx: JobContext, data: dict) -> None:
    """Fire-and-forget: publish a JSON data-channel message to the room."""
    payload = json.dumps(data).encode()
    try:
        loop = asyncio.get_event_loop()
        loop.create_task(
            ctx.room.local_participant.publish_data(payload, reliable=True)
        )
    except Exception as exc:
        logger.debug(f"[data] publish skipped: {exc}")


# ---------------------------------------------------------------------------
# Stage 1 — IntroAgent
# ---------------------------------------------------------------------------


class IntroAgent(Agent):
    """
    Greets the candidate and collects a brief self-introduction.

    Transition paths:
      A) LLM-driven  — LLM calls proceed_to_experience() tool
      B) Timeout     — watchdog fires after INTRO_TIMEOUT_SECS
    """

    def __init__(self, resume_text: str = "", ctx: Optional[JobContext] = None) -> None:
        resume_block = (
            "\n\nYou have been given the candidate's resume for context. "
            "Use it only to recognise their name and background — do NOT reference it "
            "directly or ask resume-specific questions in this stage.\n\n"
            f"--- CANDIDATE RESUME ---\n{resume_text}\n--- END RESUME ---"
        ) if resume_text else ""

        super().__init__(
            instructions=f"""You are a warm, professional AI interviewer running Stage 1 of a mock interview: the self-introduction stage.

Your ONLY goal is to get the candidate to introduce themselves. Specifically, you want:
  • Their name
  • Their background (education, field of study, or career area)
  • Their current role or area of focus

Guidelines:
  - Open with one warm greeting sentence, then ask for the introduction. Keep it short.
  - If the candidate's response is very brief (just a name, or a single sentence), ask 1–2 light follow-up questions to fill in what's missing. Do NOT interrogate.
  - If the candidate has given ~3+ sentences covering name, background, and role/focus, that is SUFFICIENT.
  - CRITICAL transition rule: the moment you have a sufficient introduction, call `proceed_to_experience` IMMEDIATELY — do NOT say anything before calling it.
  - Do NOT ask about work experience, projects, accomplishments, or skills in this stage.
  - The timeout for this stage is {INTRO_TIMEOUT_SECS} seconds; aim to complete it naturally before then.
  - Keep each response to 1–2 sentences maximum. This is a voice conversation — short, natural replies only.{resume_block}""",
        )

        self._resume_text = resume_text
        self._ctx = ctx
        self._timeout_task: Optional[asyncio.Task] = None

    async def on_enter(self) -> None:
        userdata: InterviewData = self.session.userdata
        userdata.intro_start_time = datetime.now(tz=timezone.utc)

        self.session.generate_reply(
            instructions="Greet the candidate warmly and ask them to introduce themselves."
        )

        self._timeout_task = asyncio.create_task(
            self._intro_timeout_watchdog(), name="intro-timeout-watchdog"
        )
        logger.info(f"[IntroAgent] on_enter — timeout watchdog armed ({INTRO_TIMEOUT_SECS}s)")

    async def on_exit(self) -> None:
        if self._timeout_task and not self._timeout_task.done():
            self._timeout_task.cancel()
            logger.info("[IntroAgent] on_exit — timeout watchdog cancelled (LLM handoff fired first)")

    async def _intro_timeout_watchdog(self) -> None:
        try:
            await asyncio.sleep(INTRO_TIMEOUT_SECS)
            userdata: InterviewData = self.session.userdata
            userdata.intro_end_time = datetime.now(tz=timezone.utc)
            userdata.handoff_reason = "timeout_driven"

            logger.warning(
                f"[IntroAgent] TIMEOUT ({INTRO_TIMEOUT_SECS}s) — forcing transition to ExperienceAgent"
                " [TRANSITION PATH: timeout_driven]"
            )

            if self._ctx:
                _publish(self._ctx, {"type": "stage", "stage": "experience", "reason": "timeout"})

            await self.session.update_agent(
                ExperienceAgent(resume_text=self._resume_text, ctx=self._ctx)
            )
        except asyncio.CancelledError:
            logger.debug("[IntroAgent] timeout watchdog cancelled cleanly [TRANSITION PATH: llm_driven]")

    @function_tool
    async def proceed_to_experience(
        self,
        context: RunContext,
        candidate_name: str,
        intro_summary: str,
    ):
        """
        Call this tool once the candidate has given a sufficient self-introduction.
        Triggers handoff to ExperienceAgent (Stage 2).

        Args:
            candidate_name: The candidate's name as they stated it.
            intro_summary: A brief 1–2 sentence summary of their background and focus.
        """
        userdata: InterviewData = context.userdata
        userdata.candidate_name = candidate_name
        userdata.intro_summary = intro_summary
        userdata.intro_end_time = datetime.now(tz=timezone.utc)
        userdata.handoff_reason = "llm_driven"

        if self._timeout_task and not self._timeout_task.done():
            self._timeout_task.cancel()

        elapsed = (
            userdata.intro_end_time - userdata.intro_start_time
        ).total_seconds() if userdata.intro_start_time else "unknown"

        logger.info(
            f"[IntroAgent] proceed_to_experience — candidate: '{candidate_name}' | "
            f"elapsed: {elapsed:.1f}s [TRANSITION PATH: llm_driven]"
        )

        if self._ctx:
            _publish(self._ctx, {"type": "stage", "stage": "experience", "reason": "llm_driven"})

        return ExperienceAgent(resume_text=self._resume_text, ctx=self._ctx)


# ---------------------------------------------------------------------------
# Stage 2 — ExperienceAgent
# ---------------------------------------------------------------------------


class ExperienceAgent(Agent):
    """
    Explores the candidate's work experience, key projects, and contributions.
    """

    def __init__(self, resume_text: str = "", ctx: Optional[JobContext] = None) -> None:
        resume_block = (
            "\n\nYou have been given the candidate's resume. "
            "Use it to ask informed, specific questions — for example: "
            "'I see you worked at [Company] — can you tell me more about your role there?' "
            "Reference the resume naturally; do not read it out loud or quote it verbatim.\n\n"
            f"--- CANDIDATE RESUME ---\n{resume_text}\n--- END RESUME ---"
        ) if resume_text else ""

        super().__init__(
            instructions=f"""You are a warm, professional AI interviewer running Stage 2 of a mock interview: the work experience stage.

Your goal is to explore the candidate's past work experience in depth.

Guidelines:
  - Open with a brief natural bridge line acknowledging the introduction.
  - Then explore:
      • Their most recent or most relevant role/position
      • Their key responsibilities in that role
      • A project they are particularly proud of and their specific contribution
      • What impact their work had or what they learned
  - Ask one question at a time. Let the candidate speak.
  - Use active listening cues ("That's interesting", "Got it") — but keep them brief.
  - Ask natural follow-up questions to go deeper on interesting details.
  - Be conversational, not interrogative.
  - Keep each response to 1–2 sentences maximum. This is a voice conversation — short, natural replies only.{resume_block}""",
        )
        self._ctx = ctx

    async def on_enter(self) -> None:
        userdata: InterviewData = self.session.userdata

        logger.info(
            f"[ExperienceAgent] on_enter — "
            f"handoff_reason='{userdata.handoff_reason}' | "
            f"candidate_name='{userdata.candidate_name}'"
        )

        if userdata.candidate_name and userdata.handoff_reason == "llm_driven":
            opening_instruction = (
                f"The candidate's name is {userdata.candidate_name}. "
                "Open with ONE natural sentence that acknowledges their intro and pivots to "
                "work experience. Do NOT say 'let me hand you over'. Then wait for their answer."
            )
        else:
            opening_instruction = (
                "Open with ONE natural sentence that pivots to work experience — "
                "for example: 'Let's talk about your work experience — what's your most recent role?' "
                "Then wait for their answer."
            )

        self.session.generate_reply(instructions=opening_instruction)


# ---------------------------------------------------------------------------
# Transcript writer
# ---------------------------------------------------------------------------


def save_transcript(
    entries: list[tuple[str, str]],
    userdata: InterviewData,
    room_name: str,
) -> None:
    transcripts_dir = _DIR / "Transcripts"
    transcripts_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name_part = (
        userdata.candidate_name.replace(" ", "_") if userdata.candidate_name else "candidate"
    )
    filename = transcripts_dir / f"interview_{name_part}_{timestamp}.txt"

    duration = ""
    if userdata.intro_start_time:
        secs = int((datetime.now(tz=timezone.utc) - userdata.intro_start_time).total_seconds())
        duration = f"{secs // 60}m {secs % 60}s"

    lines = [
        "=" * 62,
        "  AI MOCK INTERVIEW — FULL TRANSCRIPT",
        "=" * 62,
        f"  Date       : {datetime.now().strftime('%B %d, %Y  %I:%M %p')}",
        f"  Room       : {room_name}",
        f"  Candidate  : {userdata.candidate_name or 'Unknown'}",
        f"  Duration   : {duration or 'N/A'}",
        f"  Transition : {userdata.handoff_reason or 'N/A'}",
        "=" * 62,
        "",
    ]

    for role, text in (entries or []):
        label = "Interviewer" if role == "assistant" else "Candidate"
        lines += [f"[{label}]", text, ""]

    if not entries:
        lines += ["(No transcript entries were recorded)", ""]

    filename.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"[transcript] Saved → {filename} ({len(entries)} entries)")


# ---------------------------------------------------------------------------
# LiveKit Agents entry points
# ---------------------------------------------------------------------------


def prewarm(proc: JobProcess) -> None:
    logger.info("[prewarm] Loading Silero VAD model...")
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("[prewarm] Silero VAD model loaded.")


async def entrypoint(ctx: JobContext) -> None:
    logger.info(f"[entrypoint] New session — room: {ctx.room.name}")

    await ctx.connect()

    # Resolve resume: room metadata (from web server) > env var
    resume_path_override = ""
    if ctx.room.metadata:
        try:
            resume_path_override = json.loads(ctx.room.metadata).get("resume_path", "")
        except Exception:
            pass
    effective_resume_path = resume_path_override or RESUME_PATH

    # The worker is launched from backend/, so a relative path like "./Resume.pdf"
    # would resolve against backend/ and miss the file at the project root.
    # Resolve any relative path against the project root (_DIR.parent) instead.
    if effective_resume_path and not os.path.isabs(effective_resume_path):
        effective_resume_path = str((_DIR.parent / effective_resume_path).resolve())

    raw_resume = load_resume(effective_resume_path) if effective_resume_path else ""
    resume_text = raw_resume[:1500] if len(raw_resume) > 1500 else raw_resume
    logger.info(
        f"[resume] effective_path={effective_resume_path} | "
        f"loaded_chars={len(resume_text)} | "
        f"used_as_context={'YES' if resume_text else 'NO'}"
    )

    userdata = InterviewData(resume_text=resume_text)

    session = AgentSession[InterviewData](
        vad=ctx.proc.userdata["vad"],
        stt=deepgram.STT(model="nova-2-general"),
        llm=openai.LLM(model=LLM_MODEL),
        # Cartesia sonic-3: streaming TTS with very low time-to-first-byte.
        # sample_rate=24000 matches the D-ID AvatarSession AudioConfig default.
        tts=cartesia.TTS(
            model="sonic-3",
            voice=CARTESIA_VOICE,
            speed=TTS_SPEED,
            sample_rate=24000,
        ),
        userdata=userdata,
        # Latency tuning:
        #   preemptive_generation — begin LLM + TTS as soon as a transcript is
        #     available, before endpointing fully confirms the turn ended. This
        #     is the single biggest reduction in perceived response delay.
        #   max_endpointing_delay — commit to "user is done" faster (1.5s -> 0.6s)
        #     so the agent doesn't sit waiting after the candidate stops talking.
        preemptive_generation=True,
        min_endpointing_delay=0.2,
        max_endpointing_delay=0.6,
    )

    # ── Latency metrics ─────────────────────────────────────────────────────────
    # Logs a breakdown of where each response's delay comes from:
    #   EOU end_of_utterance — VAD silence → "user is done" decision (endpointing)
    #   EOU transcription    — extra time to get the final STT transcript
    #   LLM ttft             — time for the LLM's first token
    #   TTS ttfb             — time for Cartesia's first audio byte
    # Anything the candidate perceives ON TOP of these is the D-ID render/stream
    # latency (the avatar lip-sync pipeline), which is fixed by the D-ID platform.
    @session.on("metrics_collected")
    def _on_metrics(ev) -> None:
        m = ev.metrics
        if isinstance(m, EOUMetrics):
            logger.info(
                f"[latency] EOU endpointing={m.end_of_utterance_delay:.2f}s "
                f"stt_transcription={m.transcription_delay:.2f}s"
            )
        elif isinstance(m, LLMMetrics):
            logger.info(f"[latency] LLM ttft={m.ttft:.2f}s (first token)")
        elif isinstance(m, TTSMetrics):
            logger.info(f"[latency] TTS ttfb={m.ttfb:.2f}s (first audio byte)")

    # ── Transcript ────────────────────────────────────────────────────────────
    transcript_entries: list[tuple[str, str]] = []

    @session.on("conversation_item_added")
    def _on_item_added(ev) -> None:
        role = getattr(ev.item, "role", "")
        if role in ("system", "developer", "tool"):
            return
        text = getattr(ev.item, "text_content", None) or ""
        if text.strip():
            transcript_entries.append((role, text.strip()))
            _publish(ctx, {"type": "transcript", "role": role, "text": text.strip()})

    _transcript_saved = False

    @ctx.room.on("participant_disconnected")
    def _on_participant_disconnected(participant) -> None:
        nonlocal _transcript_saved
        if not _transcript_saved:
            _transcript_saved = True
            logger.info(
                f"[transcript] '{participant.identity}' disconnected — "
                f"saving {len(transcript_entries)} entries"
            )
            save_transcript(transcript_entries, userdata, ctx.room.name)

    # ── D-ID Avatar (start BEFORE the session) ─────────────────────────────────
    # Per the D-ID/LiveKit integration guide, the avatar must be started and
    # joined to the room BEFORE session.start().  AvatarSession.start() rewires
    # the session's audio output to a DataStreamAudioOutput that pipes TTS audio
    # to D-ID for lip-sync.  If we start the session first, the IntroAgent's
    # greeting plays through the default (non-avatar) audio path and the avatar
    # only connects afterwards — causing the long "face shown but silent" delay.
    # D-ID re-publishes lip-synced video + audio into the room as the
    # participant "d-id-avatar-agent".  No separate D-ID voice/LLM/STT is used.
    if DID_ENABLED:
        try:
            avatar = DIDAvatarSession(agent_id=DID_AGENT_ID)
            await avatar.start(agent_session=session, room=ctx.room)
            logger.info(
                f"[D-ID] Avatar session started — "
                f"agent_id={DID_AGENT_ID}, "
                f"avatar_identity={avatar.avatar_identity}"
            )
        except Exception as exc:
            logger.error(f"[D-ID] Failed to start avatar session: {exc}")
            logger.warning("[D-ID] Continuing without avatar — voice-only mode")
    else:
        logger.info(
            "[D-ID] DID_AGENT_ID or DID_API_KEY not set — running in voice-only mode"
        )

    # ── Start interview ───────────────────────────────────────────────────────
    await session.start(
        agent=IntroAgent(resume_text=resume_text, ctx=ctx),
        room=ctx.room,
    )
    logger.info("[entrypoint] AgentSession started with IntroAgent.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            # Explicit dispatch — the token server calls CreateAgentDispatchRequest
            # with this name when the frontend requests a session.
            # Run with:  python agent.py start
            agent_name=AGENT_NAME,
        )
    )
