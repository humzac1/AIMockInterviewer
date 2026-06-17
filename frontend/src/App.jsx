/**
 * AI Mock Interview — Main Component
 *
 * Architecture
 * ─────────────
 * 1. On mount, fetches a subscribe+publish token from the backend (/token).
 * 2. Creates a livekit-client Room and connects.
 * 3. Subscribes to the D-ID avatar participant ("d-id-avatar-agent"):
 *      • Video track → rendered as the main avatar face
 *      • Audio track → livekit-client handles playback automatically
 * 4. Enables the local microphone so the agent can hear the candidate.
 * 5. Listens for data-channel messages to track interview stage transitions.
 *
 * The frontend never calls D-ID's API directly — all avatar logic is in the
 * Python backend.  D-ID's video arrives as a normal WebRTC track via LiveKit.
 */

import { useState, useEffect, useRef, useCallback } from 'react'
import {
  Room,
  RoomEvent,
  Track,
  ConnectionState,
  createLocalAudioTrack,
} from 'livekit-client'
import MicIndicator from './MicIndicator.jsx'
import './App.css'

// ── Constants ────────────────────────────────────────────────────────────────

const TOKEN_ENDPOINT = import.meta.env.VITE_TOKEN_ENDPOINT || 'http://localhost:8000/token'

/** Identity of the D-ID avatar participant in the LiveKit room */
const AVATAR_IDENTITY = 'd-id-avatar-agent'

// ── App ───────────────────────────────────────────────────────────────────────

export default function App() {
  const [connState, setConnState]     = useState('idle')      // idle | connecting | connected | reconnecting | disconnected | error
  const [avatarReady, setAvatarReady] = useState(false)       // D-ID video track attached
  const [micActive, setMicActive]     = useState(false)       // local participant is an active speaker
  const [stage, setStage]             = useState('intro')     // 'intro' | 'experience'
  const [errorMsg, setErrorMsg]       = useState(null)

  const videoRef = useRef(null)   // <video> element for the D-ID avatar
  const roomRef  = useRef(null)   // livekit Room instance

  // ── Connect on mount ───────────────────────────────────────────────────────
  useEffect(() => {
    let mounted = true

    async function connect() {
      setConnState('connecting')

      // 1. Fetch a LiveKit token from the backend token server
      let token, livekitUrl
      try {
        const res = await fetch(TOKEN_ENDPOINT)
        if (!res.ok) throw new Error(`Token request failed: ${res.status} ${res.statusText}`)
        const json = await res.json()
        token      = json.token
        livekitUrl = json.url
        if (!token || !livekitUrl) throw new Error('Token response missing "token" or "url"')
      } catch (err) {
        console.error('[token] Failed to fetch token:', err)
        if (mounted) { setErrorMsg(err.message); setConnState('error') }
        return
      }

      if (!mounted) return

      // 2. Create a Room with sensible audio capture defaults
      const room = new Room({
        audioCaptureDefaults: {
          autoGainControl:   true,
          echoCancellation:  true,
          noiseSuppression:  true,
        },
        adaptiveStream: true,
        dynacast:       false,   // no simulcast for audio-only publishers
      })
      roomRef.current = room

      // ── Room event listeners ──────────────────────────────────────────────

      room.on(RoomEvent.Connected, async () => {
        console.log(`[room] Connected to room: "${room.name}"`)
        if (mounted) setConnState('connected')

        // Enable the local microphone so the LiveKit agent can hear us
        try {
          await room.localParticipant.setMicrophoneEnabled(true)
          console.log('[mic] Local microphone enabled')
        } catch (err) {
          console.warn('[mic] Could not enable microphone:', err)
        }
      })

      room.on(RoomEvent.ConnectionStateChanged, state => {
        if (state === ConnectionState.Reconnecting) {
          console.log('[room] Reconnecting…')
          if (mounted) setConnState('reconnecting')
        }
      })

      room.on(RoomEvent.Disconnected, reason => {
        console.log('[room] Disconnected. Reason:', reason)
        if (mounted) { setConnState('disconnected'); setAvatarReady(false) }
      })

      // 3. Subscribe to the D-ID avatar participant's tracks
      room.on(RoomEvent.TrackSubscribed, (track, _publication, participant) => {
        if (participant.identity !== AVATAR_IDENTITY) return

        if (track.kind === Track.Kind.Video) {
          console.log('[avatar] Video track received from', AVATAR_IDENTITY)
          if (videoRef.current) track.attach(videoRef.current)
          if (mounted) setAvatarReady(true)
        }

        if (track.kind === Track.Kind.Audio) {
          // livekit-client automatically plays remote audio tracks when attached
          // to an <audio> element; calling attach() with no arg creates one.
          console.log('[avatar] Audio track received from', AVATAR_IDENTITY)
          track.attach()   // creates a hidden <audio> and starts playback
        }
      })

      room.on(RoomEvent.TrackUnsubscribed, (track, _publication, participant) => {
        if (participant.identity !== AVATAR_IDENTITY) return
        if (track.kind === Track.Kind.Video) {
          console.log('[avatar] Video track removed from', AVATAR_IDENTITY)
          track.detach()
          if (mounted) setAvatarReady(false)
        }
        if (track.kind === Track.Kind.Audio) {
          track.detach()
        }
      })

      // 4. Mic activity indicator
      room.on(RoomEvent.ActiveSpeakersChanged, speakers => {
        const localSpeaking = speakers.some(
          s => s.identity === room.localParticipant?.identity
        )
        if (mounted) setMicActive(localSpeaking)
      })

      // 5. Stage transitions (sent by the Python agent via data channel)
      room.on(RoomEvent.DataReceived, payload => {
        try {
          const data = JSON.parse(new TextDecoder().decode(payload))
          if (data.type === 'stage') {
            console.log('[stage] Agent stage transition →', data.stage, '| reason:', data.reason)
            if (mounted) setStage(data.stage)
          }
        } catch (_) { /* non-JSON data packets are silently ignored */ }
      })

      // Also listen for room metadata changes (optional — agent may not set these)
      room.on(RoomEvent.RoomMetadataChanged, metadata => {
        try {
          const meta = JSON.parse(metadata)
          if (meta?.stage) {
            console.log('[stage] Room metadata stage transition →', meta.stage)
            if (mounted) setStage(meta.stage)
          }
        } catch (_) {}
      })

      // Log when the D-ID avatar agent joins
      room.on(RoomEvent.ParticipantConnected, participant => {
        if (participant.identity === AVATAR_IDENTITY) {
          console.log('[avatar] D-ID avatar agent joined the room')
        }
      })

      room.on(RoomEvent.ParticipantDisconnected, participant => {
        if (participant.identity === AVATAR_IDENTITY) {
          console.log('[avatar] D-ID avatar agent left the room')
          if (mounted) setAvatarReady(false)
        }
      })

      // 6. Connect to the LiveKit room
      try {
        await room.connect(livekitUrl, token, { autoSubscribe: true })
      } catch (err) {
        console.error('[room] Connection failed:', err)
        if (mounted) { setErrorMsg(err.message); setConnState('error') }
      }
    }

    connect()

    return () => {
      mounted = false
      roomRef.current?.disconnect()
    }
  }, [])

  // ── Render ─────────────────────────────────────────────────────────────────

  const isLive       = connState === 'connected'
  const isConnecting = connState === 'connecting' || connState === 'reconnecting'

  return (
    <div className="app">

      {/* ── Avatar video ───────────────────────────────────────────────── */}
      <div className="video-wrap">
        {/* Shown while the avatar hasn't published its track yet */}
        {!avatarReady && (
          <div className="avatar-placeholder">
            <div className="avatar-placeholder-icon">🎙</div>
            <p className="avatar-placeholder-text">
              {isConnecting && 'Connecting to interview room…'}
              {isLive       && 'Waiting for interviewer…'}
              {connState === 'disconnected' && 'Session ended'}
              {connState === 'error'        && `Error: ${errorMsg}`}
              {connState === 'idle'         && 'Starting…'}
            </p>
            {isConnecting && <div className="spinner" />}
          </div>
        )}

        {/* The D-ID avatar video — hidden until the track arrives */}
        <video
          ref={videoRef}
          className={`avatar-video ${avatarReady ? 'visible' : ''}`}
          autoPlay
          playsInline
          muted={false}
        />
      </div>

      {/* ── Bottom HUD ────────────────────────────────────────────────── */}
      <div className="hud">

        {/* Stage badge */}
        <div className={`stage-badge ${stage}`}>
          {stage === 'intro'
            ? <><span className="stage-icon">📋</span> Introduction</>
            : <><span className="stage-icon">💼</span> Work Experience</>
          }
        </div>

        {/* Mic indicator */}
        <MicIndicator isActive={micActive} isConnected={isLive} />

        {/* Connection status pill */}
        <div className={`conn-pill ${connState}`}>
          <span className="conn-dot" />
          <span className="conn-label">
            {connState === 'connected'    && 'Live'}
            {connState === 'connecting'   && 'Connecting'}
            {connState === 'reconnecting' && 'Reconnecting'}
            {connState === 'disconnected' && 'Ended'}
            {connState === 'error'        && 'Error'}
            {connState === 'idle'         && 'Starting'}
          </span>
        </div>

      </div>
    </div>
  )
}
