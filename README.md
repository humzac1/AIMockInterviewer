# AI Mock Interview — D-ID Avatar + LiveKit

A two-stage voice-based mock interview system with a live lip-sync avatar face
powered by D-ID.  The AI interviewer's voice (OpenAI TTS) is piped directly into
D-ID for lip-sync — D-ID acts as the visual layer only.

```
┌──────────────────────────────────────────────────────────────────┐
│ React frontend  (localhost:3000)                                  │
│   livekit-client → subscribes to D-ID avatar video+audio tracks  │
│   Local microphone → published so the agent can hear candidate    │
└──────────────────────────────────────────────────────────────────┘
          ▲                              ▲
          │ WebRTC (LiveKit)             │ WebRTC (LiveKit)
          ▼                             ▼
┌─────────────────────┐    ┌────────────────────────────────────┐
│ D-ID avatar agent   │    │ Python LiveKit Agent               │
│ "d-id-avatar-agent" │◄───│  STT: Deepgram Nova-2              │
│  publishes video    │    │  LLM: OpenAI gpt-4o-mini           │
│  + audio tracks     │    │  TTS: OpenAI alloy                 │
└─────────────────────┘    │  Avatar: livekit-plugins-did       │
                           │    └─ routes TTS audio to D-ID     │
                           │       via LiveKit data stream       │
                           └────────────────────────────────────┘
```

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.11+ |
| Node.js | 18+ |
| npm | 9+ |

Accounts / API keys needed:
- [LiveKit Cloud](https://livekit.io) project
- [OpenAI](https://platform.openai.com) API key
- [Deepgram](https://deepgram.com) API key
- [D-ID Studio](https://studio.d-id.com) agent + API key

---

## Setup

### 1. Backend environment

```bash
cd backend
cp .env.example .env.local
# Edit .env.local and fill in all values
```

Key variables:

| Variable | Description |
|----------|-------------|
| `LIVEKIT_URL` | `wss://your-project.livekit.cloud` |
| `LIVEKIT_API_KEY` | From your LiveKit project |
| `LIVEKIT_API_SECRET` | From your LiveKit project |
| `OPENAI_API_KEY` | OpenAI platform key |
| `DEEPGRAM_API_KEY` | Deepgram API key |
| `DID_API_KEY` | `base64(email:apiKey)` — see D-ID dashboard → API |
| `DID_AGENT_ID` | `v2_agt_XXXXXXXX` — from studio.d-id.com agent embed code |
| `ROOM_NAME` | Must match the room the agent joins (default: `interview-room`) |

### 2. Install backend dependencies

```bash
cd backend
python -m venv .venv          # or reuse the project root venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Install frontend dependencies

```bash
cd frontend
npm install
```

---

## Running

Open **three terminals** (all from the project root):

### Terminal 1 — LiveKit agent worker (voice + D-ID)

```bash
cd backend
source ../.venv/bin/activate   # or: source .venv/bin/activate
python agent.py start
```

`start` mode registers the worker with LiveKit and waits for dispatch
requests.  The token server will trigger the dispatch when the frontend
loads.

### Terminal 2 — Token server

```bash
cd backend
source ../.venv/bin/activate
python token_server.py
# → http://localhost:8000/token
```

### Terminal 3 — React frontend

```bash
cd frontend
npm run dev
# → http://localhost:3000
```

Open **http://localhost:3000** in your browser.  Allow microphone access when
prompted.  The D-ID avatar will appear once the agent has joined the room and
D-ID has established its WebRTC connection (usually 5–15 seconds).

---

## How it works

### Voice passthrough (no D-ID voice)

`livekit-plugins-did`'s `AvatarSession.start()` calls
`session.output.replace_audio_tail(DataStreamAudioOutput(...))` internally.
This replaces the normal audio publish path with a LiveKit data stream that
sends raw TTS PCM audio frames directly to D-ID.

D-ID uses the audio to drive lip-sync on the avatar face and re-publishes the
result as a standard LiveKit participant (`d-id-avatar-agent`) with:
- A **video track** — the lip-synced avatar face
- An **audio track** — the original TTS audio, replayed for the browser

The frontend subscribes to both tracks with `autoSubscribe: true`.  No D-ID
voice provider, LLM, or STT is involved.

### Stage transitions

When IntroAgent hands off to ExperienceAgent (either via LLM tool call or the
90-second timeout), the agent publishes a data-channel message:

```json
{ "type": "stage", "stage": "experience", "reason": "llm_driven" }
```

The frontend listens on `RoomEvent.DataReceived` and updates the stage badge.

### Console output to watch

| Log line | What it means |
|----------|---------------|
| `[room] Connected to room: "interview-room"` | Frontend joined LiveKit |
| `[avatar] D-ID avatar agent joined the room` | D-ID is in the room |
| `[avatar] Video track received from d-id-avatar-agent` | Avatar face is live |
| `[stage] Agent stage transition → experience` | Handoff to Stage 2 |

---

## Project structure

```
/
├── backend/
│   ├── agent.py           LiveKit agent — voice + D-ID avatar
│   ├── token_server.py    aiohttp HTTP server, GET /token
│   ├── requirements.txt
│   ├── .env.local         Your secrets (gitignored)
│   ├── .env.example       Template
│   └── Transcripts/       Auto-created; one .txt per session
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx        Room connection + avatar video rendering
│   │   ├── MicIndicator.jsx
│   │   ├── App.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── .env               VITE_TOKEN_ENDPOINT=http://localhost:8000/token
│
└── README.md
```

---

## Troubleshooting

**Avatar video never appears**
- Check that `DID_AGENT_ID` and `DID_API_KEY` are set and correct in `backend/.env.local`
- Watch `agent.py` terminal for `[D-ID] Avatar session started` or error messages
- Confirm your D-ID Studio agent is published and uses the "expressive" avatar type

**"Token request failed"**
- Make sure `python token_server.py` is running and reachable at `localhost:8000`
- Check that `ROOM_NAME` and `AGENT_NAME` match in `.env.local` for both `agent.py` and `token_server.py`

**Microphone not working**
- Allow microphone access in the browser when prompted
- Check browser console for `[mic] Could not enable microphone`

**No audio from the avatar**
- The D-ID avatar publishes its own audio track via WebRTC — make sure the
  browser hasn't blocked autoplay.  Clicking anywhere on the page usually
  unblocks it.
