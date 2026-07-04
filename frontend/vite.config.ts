import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
  ],
  server: {
    proxy: {
      // Proxies /api/* requests to the FastAPI backend
      // so the frontend never has to hardcode localhost:8000
      '/api': 'http://localhost:8000',
    },
  },
})