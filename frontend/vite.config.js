import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    // Proxy /token to the backend token server so the browser doesn't hit CORS
    // in development. Remove if you rely on the aiohttp CORS headers instead.
    // proxy: {
    //   '/token': 'http://localhost:8000',
    // },
  },
})
