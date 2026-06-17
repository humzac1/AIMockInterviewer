"""
AI Mock Interview System — LiveKit Agents 1.x
==============================================
Two-stage mock interview using multi-agent handoff:
  Stage 1  →  IntroAgent      (self-introduction)
  Stage 2  →  ExperienceAgent (past work experience)

Transition paths:
  A) LLM-driven  — IntroAgent's LLM calls `proceed_to_experience` when it
                   judges the candidate has given a sufficient intro.
  B) Timeout     — A background asyncio watchdog fires after INTRO_TIMEOUT_SECS
                   and calls session.update_agent() directly, bypassing the LLM.

Only ONE path fires per session; whichever runs first cancels/prevents the other.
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
from livekit.plugins import deepgram, openai, silero

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Load from .env.local first, then fall back to .env
load_dotenv(dotenv_path=".env.local")
load_dotenv()

logger = logging.getLogger("mock-interview")

# How long IntroAgent waits (seconds) before forcing the handoff to
# ExperienceAgent if the LLM hasn't done so already.
# Override at runtime: INTRO_TIMEOUT_SECS=120 python main.py dev
INTRO_TIMEOUT_SECS: int = int(os.getenv("INTRO_TIMEOUT_SECS", "90"))

# OpenAI model used for the LLM
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

# TTS voice speed — 1.0 is normal, <1.0 is slower, >1.0 is faster (range: 0.25–4.0)
TTS_SPEED: float = float(os.getenv("TTS_SPEED", "1.0"))

# Cartesia voice ID — find more at https://play.cartesia.ai/voices
# Default: "Barbershop Man" — warm, clear, professional
CARTESIA_VOICE_ID: str = os.getenv(
    "CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091"
)

# Optional path to a candidate resume file (.pdf or .txt).
# Set RESUME_PATH in .env.local to enable resume-aware questioning.
RESUME_PATH: str = os.getenv("RESUME_PATH", "")


# ---------------------------------------------------------------------------
# Resume loader — called once at session start
# ---------------------------------------------------------------------------


def load_resume(path: str) -> str:
    """
    Extract text from a PDF or plain-text resume file.
    Returns an empty string (gracefully) if the file is missing or
    pypdf is not installed, so the rest of the system keeps working.
    """
    p = Path(path)
    if not p.exists():
        logger.warning(f"[resume] File not found: {path} — running without resume context")
        return ""

    suffix = p.suffix.lower()
    if suffix == ".pdf":
        try:
            import pypdf  # optional dependency
            reader = pypdf.PdfReader(str(p))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            logger.info(
                f"[resume] Loaded PDF resume: {p.name} "
                f"({len(reader.pages)} pages, {len(text)} chars)"
            )
            return text.strip()
        except ImportError:
            logger.error(
                "[resume] pypdf is not installed. "
                "Run: pip install pypdf   — skipping resume context"
            )
            return ""
    else:
        # Plain text / markdown resume
        text = p.read_text(encoding="utf-8", errors="ignore")
        logger.info(f"[resume] Loaded text resume: {p.name} ({len(text)} chars)")
        return text.strip()

# ---------------------------------------------------------------------------
# Shared state dataclass — travels with the session across agent handoffs
# ---------------------------------------------------------------------------


@dataclass
class InterviewData:
    """
    Persisted in AgentSession.userdata so every agent can read/write it.
    IntroAgent populates name + intro_summary; ExperienceAgent reads them
    to personalise its opening.
    """

    candidate_name: str = ""
    intro_summary: str = ""

    # Resume text loaded at session start; empty string if no resume was provided.
    # Both agents read this so neither needs to be passed the text as a constructor arg.
    resume_text: str = ""

    # Timestamps for analytics / debugging
    intro_start_time: Optional[datetime] = None
    intro_end_time: Optional[datetime] = None

    # Records which transition path fired: "llm_driven" | "timeout_driven"
    handoff_reason: str = ""


# ---------------------------------------------------------------------------
# Stage 1 — IntroAgent
# ---------------------------------------------------------------------------


class IntroAgent(Agent):
    """
    Greets the candidate and collects a brief self-introduction.

    Handoff logic (two paths — only one fires):
      Path A (LLM-driven):  the LLM calls proceed_to_experience() once it
                            judges the intro is sufficient.
      Path B (timeout):     _intro_timeout_watchdog() fires after
                            INTRO_TIMEOUT_SECS seconds and calls
                            session.update_agent() directly.

    on_exit() cancels the watchdog task so it can never double-fire after
    the LLM-driven path has already handed off.
    """

    def __init__(self, resume_text: str = "") -> None:
        # Build an optional resume block to append to the system prompt.
        # IntroAgent uses the resume only to confirm/contextualise what the
        # candidate says — it does NOT quiz them on it at this stage.
        resume_block = (
            f"\n\nYou have been given the candidate's resume for context. "
            "Use it only to recognise their name and background when they mention it — "
            "do NOT reference it directly or ask resume-specific questions in this stage.\n\n"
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
  - CRITICAL transition rule: the moment you have a sufficient introduction, call `proceed_to_experience` IMMEDIATELY — do NOT say anything before calling it. No summary, no "let's move on", no "great, let's proceed". Spoken words before the tool call create an awkward double-announcement because the system speaks a transition line automatically. Silence before the tool call → smooth handoff. Words before the tool call → jarring repetition.
  - Do NOT ask about work experience, projects, accomplishments, or skills in this stage — that belongs to Stage 2.
  - The timeout for this stage is {INTRO_TIMEOUT_SECS} seconds; aim to complete it naturally before then.
  - Keep each response to 1–2 sentences maximum. This is a voice conversation — short, natural replies only.{resume_block}""",
        )

        self._resume_text = resume_text  # stored so we can forward it to ExperienceAgent

        # Handle to the background watchdog task — kept so we can cancel it
        # if the organic (LLM-driven) handoff fires first.
        self._timeout_task: Optional[asyncio.Task] = None

    async def on_enter(self) -> None:
        """
        Fires when IntroAgent becomes the active agent.
        1. Records the stage start time.
        2. Sends the greeting.
        3. Arms the timeout watchdog.
        """
        userdata: InterviewData = self.session.userdata
        userdata.intro_start_time = datetime.now(tz=timezone.utc)

        # Generate the opening greeting (non-blocking — schedules LLM reply)
        self.session.generate_reply(
            instructions="Greet the candidate warmly and ask them to introduce themselves."
        )

        # --- Timeout watchdog (Path B) ---
        # asyncio.create_task schedules _intro_timeout_watchdog to run
        # concurrently. If the LLM-driven handoff (Path A) fires first,
        # on_exit() will cancel this task before it reaches update_agent().
        self._timeout_task = asyncio.create_task(
            self._intro_timeout_watchdog(),
            name="intro-timeout-watchdog",
        )

        logger.info(
            "[IntroAgent] on_enter: greeting sent, "
            f"timeout watchdog armed ({INTRO_TIMEOUT_SECS}s)"
        )

    async def on_exit(self) -> None:
        """
        Fires when IntroAgent is deactivated (either by tool handoff or by the
        timeout watchdog itself). Cancels the watchdog to prevent a double
        transition if the LLM-driven path was the one that triggered exit.
        """
        if self._timeout_task and not self._timeout_task.done():
            self._timeout_task.cancel()
            logger.info(
                "[IntroAgent] on_exit: timeout watchdog cancelled "
                "(organic/LLM-driven handoff completed first)"
            )

    async def _intro_timeout_watchdog(self) -> None:
        """
        Background task — waits INTRO_TIMEOUT_SECS, then forces the handoff.

        If the LLM-driven handoff already happened, on_exit() will have
        cancelled this task and the CancelledError branch runs (harmless).

        This is Path B of the two-path transition design.
        """
        try:
            await asyncio.sleep(INTRO_TIMEOUT_SECS)

            # --- TIMEOUT PATH (Path B) ---
            # We reach here only if the LLM never called proceed_to_experience.
            userdata: InterviewData = self.session.userdata
            userdata.intro_end_time = datetime.now(tz=timezone.utc)
            userdata.handoff_reason = "timeout_driven"

            logger.warning(
                f"[IntroAgent] TIMEOUT ({INTRO_TIMEOUT_SECS}s elapsed) — "
                "LLM did not hand off. Forcing transition to ExperienceAgent. "
                "[TRANSITION PATH: timeout_driven]"
            )

            # session.update_agent() is the programmatic equivalent of
            # returning a new agent from a function_tool.
            # on_exit() will be called automatically, which cancels this task
            # (but by that point it's already done — harmless double-cancel).
            await self.session.update_agent(ExperienceAgent(resume_text=self._resume_text))

        except asyncio.CancelledError:
            # Normal shutdown — LLM-driven handoff (Path A) fired first.
            logger.debug(
                "[IntroAgent] timeout watchdog cancelled cleanly "
                "(LLM-driven handoff fired first) [TRANSITION PATH: llm_driven]"
            )

    # -----------------------------------------------------------------------
    # Handoff tool — called by the LLM (Path A)
    # -----------------------------------------------------------------------

    @function_tool
    async def proceed_to_experience(
        self,
        context: RunContext,
        candidate_name: str,
        intro_summary: str,
    ):
        """
        Call this tool once the candidate has given a sufficient self-introduction.
        This triggers the handoff to the ExperienceAgent (Stage 2).

        Args:
            candidate_name: The candidate's name as they stated it.
            intro_summary: A brief 1–2 sentence summary of what the candidate shared
                           (background, current role/focus area).
        """
        # --- LLM-DRIVEN PATH (Path A) ---
        userdata: InterviewData = context.userdata
        userdata.candidate_name = candidate_name
        userdata.intro_summary = intro_summary
        userdata.intro_end_time = datetime.now(tz=timezone.utc)
        userdata.handoff_reason = "llm_driven"

        # Cancel the timeout watchdog immediately — we don't need it anymore.
        # If it were allowed to run, it could call update_agent() a second time
        # after this return already initiates the handoff, causing a double
        # transition. Cancelling here is the critical guard against that race.
        if self._timeout_task and not self._timeout_task.done():
            self._timeout_task.cancel()

        elapsed = (
            userdata.intro_end_time - userdata.intro_start_time
        ).total_seconds() if userdata.intro_start_time else "unknown"

        logger.info(
            f"[IntroAgent] proceed_to_experience called — "
            f"candidate: '{candidate_name}' | elapsed: {elapsed:.1f}s "
            "[TRANSITION PATH: llm_driven]"
        )

        # Return the new agent without a spoken bridge line — ExperienceAgent's
        # on_enter() generates the transition phrase itself. Having a bridge line
        # here AND a greeting in on_enter() causes a double-announcement.
        return ExperienceAgent(resume_text=self._resume_text)


# ---------------------------------------------------------------------------
# Stage 2 — ExperienceAgent
# ---------------------------------------------------------------------------


class ExperienceAgent(Agent):
    """
    Asks the candidate about their past work experience, key projects,
    and responsibilities. Picks up smoothly from where IntroAgent left off
    using the shared InterviewData context.
    """

    def __init__(self, resume_text: str = "") -> None:
        # When a resume is available, append it to the system prompt so the LLM
        # can reference specific roles, companies, and projects by name rather
        # than asking generic "tell me about your experience" questions.
        resume_block = (
            f"\n\nYou have been given the candidate's resume. "
            "Use it to ask informed, specific questions — for example: "
            "'I see you worked at [Company] — can you tell me more about your role there?' "
            "or 'Your resume mentions [Project] — what was your contribution?' "
            "Reference the resume naturally; do not read it out loud or quote it verbatim.\n\n"
            f"--- CANDIDATE RESUME ---\n{resume_text}\n--- END RESUME ---"
        ) if resume_text else ""

        super().__init__(
            instructions=f"""You are a warm, professional AI interviewer running Stage 2 of a mock interview: the work experience stage.

Your goal is to explore the candidate's past work experience in depth.

Guidelines:
  - Open with a brief natural bridge line acknowledging the introduction (e.g., "Thanks for that introduction — let's talk about your work experience."). Do NOT use robotic filler phrases like "as an AI" or "certainly".
  - Then explore:
      • Their most recent or most relevant role/position
      • Their key responsibilities in that role
      • A project they are particularly proud of and their specific contribution
      • What impact their work had or what they learned
  - Ask one question at a time. Let the candidate speak.
  - Use active listening cues ("That's interesting", "Got it") — but keep them brief.
  - Ask natural follow-up questions to go deeper on interesting details.
  - Be conversational, not interrogative. Treat this like a friendly but professional conversation.
  - This stage does not need to end on a schedule — continue until the session closes naturally.
  - Keep each response to 1–2 sentences maximum. This is a voice conversation — short, natural replies only.{resume_block}""",
        )

    async def on_enter(self) -> None:
        """
        Fires when ExperienceAgent becomes active.
        Builds a personalised bridge line using data collected by IntroAgent,
        then generates the opening reply.
        """
        userdata: InterviewData = self.session.userdata

        logger.info(
            f"[ExperienceAgent] on_enter: "
            f"handoff_reason='{userdata.handoff_reason}' | "
            f"candidate_name='{userdata.candidate_name}'"
        )

        # Personalise the bridge line based on what IntroAgent collected.
        # The LLM-driven path has a name; the timeout path might not.
        if userdata.candidate_name and userdata.handoff_reason == "llm_driven":
            opening_instruction = (
                f"The candidate's name is {userdata.candidate_name}. "
                "Open with ONE natural sentence that acknowledges their intro and pivots to work experience — "
                f"for example: 'Great, {userdata.candidate_name} — tell me about your most recent role.' "
                "Do NOT say 'let me hand you over' or anything that sounds like a system announcement. "
                "Then wait for their answer."
            )
        else:
            opening_instruction = (
                "Open with ONE natural sentence that pivots to work experience — "
                "for example: 'Let's talk about your work experience — what's your most recent role?' "
                "Do NOT say 'let me hand you over' or anything that sounds like a system announcement. "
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
    """
    Writes the full conversation to Transcripts/<candidate>_<timestamp>.txt.
    Called automatically when the participant disconnects.

    Args:
        entries: list of (role, text) tuples collected in real-time via
                 the conversation_item_added event. role is "user" or "assistant".
    """
    os.makedirs("Transcripts", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name_part = (
        userdata.candidate_name.replace(" ", "_")
        if userdata.candidate_name
        else "candidate"
    )
    filename = f"Transcripts/interview_{name_part}_{timestamp}.txt"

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

    if entries:
        for role, text in entries:
            label = "Interviewer" if role == "assistant" else "Candidate"
            lines.append(f"[{label}]")
            lines.append(text)
            lines.append("")
    else:
        lines.append("(No transcript entries were recorded)")
        lines.append("")

    with open(filename, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    logger.info(f"[transcript] Saved → {filename} ({len(entries)} entries)")


# ---------------------------------------------------------------------------
# LiveKit Agents entry points
# ---------------------------------------------------------------------------


def prewarm(proc: JobProcess) -> None:
    """
    Called once when the worker process starts (before any sessions).
    Loading the Silero VAD model here avoids cold-start latency per session.
    """
    logger.info("[prewarm] Loading Silero VAD model...")
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("[prewarm] Silero VAD model loaded.")


async def entrypoint(ctx: JobContext) -> None:
    """
    Main session handler. Called once per interview room connection.
    Sets up the AgentSession with shared AI services and starts with IntroAgent.
    """
    logger.info(f"[entrypoint] New interview session — room: {ctx.room.name}")

    # Connect the agent to the LiveKit room
    await ctx.connect()

    # Resolve resume path: room metadata (set by the web server) takes priority
    # over the RESUME_PATH env var so each web session can carry its own file.
    resume_path_override = ""
    raw_meta = ctx.room.metadata or ""
    if raw_meta:
        try:
            meta = json.loads(raw_meta)
            resume_path_override = meta.get("resume_path", "")
        except Exception:
            pass

    effective_resume_path = resume_path_override or RESUME_PATH

    # Load resume once per session (empty string if no path is configured).
    # Truncated to 1500 chars — enough for the LLM to ask informed questions
    # without bloating every API call and adding latency.
    raw_resume = load_resume(effective_resume_path) if effective_resume_path else ""
    resume_text = raw_resume[:1500] if len(raw_resume) > 1500 else raw_resume
    if len(raw_resume) > 1500:
        logger.info(f"[resume] Truncated from {len(raw_resume)} → 1500 chars to reduce LLM latency")

    # Build the interview data container that travels between agents
    userdata = InterviewData(resume_text=resume_text)

    # AgentSession orchestrates the pipeline:
    #   VAD     → silence / speech detection
    #   STT     → speech-to-text (Deepgram Nova-2 — accurate, low latency)
    #   LLM     → conversation intelligence (OpenAI gpt-4o-mini)
    #   TTS     → Cartesia sonic-2 — WebSocket streaming, much lower latency
    #             than OpenAI TTS which chunks audio and causes choppiness
    #
    # Agents may override individual components if needed, but all share
    # these defaults. The userdata object is accessible as
    # session.userdata / context.userdata from any agent.
    session = AgentSession[InterviewData](
        vad=ctx.proc.userdata["vad"],
        stt=deepgram.STT(model="nova-2-general"),
        llm=openai.LLM(model=LLM_MODEL),
        tts=openai.TTS(model="tts-1", voice="alloy", speed=TTS_SPEED),
        userdata=userdata,
        # Start processing as soon as the user pauses briefly (0.2s silence)
        # rather than the default 0.5s, to reduce perceived response lag.
        min_endpointing_delay=0.2,
        # Don't wait more than 1.5s for a sentence to complete before responding.
        max_endpointing_delay=1.5,
    )

    # --- Transcript: collect messages in real-time, save on disconnect ---
    # Using the conversation_item_added event is more reliable than reading
    # session.history on disconnect (which may be partially torn down).
    # Each entry is (role, text): role is "user" or "assistant".
    transcript_entries: list[tuple[str, str]] = []

    @session.on("conversation_item_added")
    def _on_item_added(ev) -> None:
        # ev.item is a ChatMessage with .role and .text_content
        role = getattr(ev.item, "role", "")
        if role in ("system", "developer", "tool"):
            return  # skip system prompts and internal tool calls
        # text_content joins all string parts of the content list
        text = getattr(ev.item, "text_content", None) or ""
        if text.strip():
            transcript_entries.append((role, text.strip()))

            # Publish to the LiveKit data channel so the web UI can display
            # the conversation in real time.
            payload = json.dumps({"type": "transcript", "role": role, "text": text.strip()})
            try:
                loop = asyncio.get_event_loop()
                loop.create_task(
                    ctx.room.local_participant.publish_data(
                        payload.encode(),
                        reliable=True,
                    )
                )
            except Exception as _pub_err:
                logger.debug(f"[transcript] data-channel publish skipped: {_pub_err}")

    _transcript_saved = False

    @ctx.room.on("participant_disconnected")
    def _on_participant_disconnected(participant) -> None:
        nonlocal _transcript_saved
        if not _transcript_saved:
            _transcript_saved = True
            logger.info(
                f"[transcript] Participant '{participant.identity}' disconnected — "
                f"saving transcript ({len(transcript_entries)} entries)..."
            )
            save_transcript(transcript_entries, userdata, ctx.room.name)

    # Start the session with IntroAgent as the first active agent.
    # IntroAgent.on_enter() fires immediately after this call.
    await session.start(
        agent=IntroAgent(resume_text=resume_text),
        room=ctx.room,
    )

    logger.info("[entrypoint] AgentSession started with IntroAgent.")


# ---------------------------------------------------------------------------
# CLI entry point — `python main.py dev` or `python main.py start`
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        )
    )
