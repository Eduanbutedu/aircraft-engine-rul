import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // three.js is in its own chunk, loaded after the page text (src/three/scene.ts)
  // fonts stay separate files so the Content-Security-Policy can keep font-src 'self' (vercel.json)
  build: { chunkSizeWarningLimit: 800, assetsInlineLimit: (file) => (/\.woff2?$/.test(file) ? false : undefined) },
})
