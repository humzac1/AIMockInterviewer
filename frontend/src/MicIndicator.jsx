/**
 * MicIndicator
 * ─────────────
 * Shows animated audio bars when the local participant is speaking,
 * and a static muted icon when they are not.
 *
 * Props
 *   isActive    — true while the local participant is detected as an active speaker
 *   isConnected — true once the LiveKit room is fully connected
 */
export default function MicIndicator({ isActive, isConnected }) {
  if (!isConnected) {
    return (
      <div className="mic-indicator muted" title="Microphone">
        <svg className="mic-icon" viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3z" opacity=".4"/>
          <path d="M17 11a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.93V20H9v2h6v-2h-2v-2.07A7 7 0 0 0 19 11h-2z"/>
        </svg>
        <span className="mic-label">Mic off</span>
      </div>
    )
  }

  return (
    <div className={`mic-indicator ${isActive ? 'speaking' : 'listening'}`} title="Microphone">
      {isActive ? (
        <div className="mic-bars" aria-label="Speaking">
          {[1, 2, 3, 4, 5].map(i => (
            <span key={i} className={`mic-bar bar-${i}`} />
          ))}
        </div>
      ) : (
        <svg className="mic-icon" viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3z"/>
          <path d="M17 11a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.93V20H9v2h6v-2h-2v-2.07A7 7 0 0 0 19 11h-2z"/>
        </svg>
      )}
      <span className="mic-label">
        {isActive ? 'Speaking' : 'Listening'}
      </span>
    </div>
  )
}
