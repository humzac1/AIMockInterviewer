import { createRoot } from 'react-dom/client'
import App from './App.jsx'

// StrictMode intentionally removed: it double-invokes useEffect in dev mode,
// causing two simultaneous /token fetches → two agent dispatches → two agents
// fighting in the same LiveKit room.
createRoot(document.getElementById('root')).render(<App />)
