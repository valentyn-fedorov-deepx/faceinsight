import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Зібраний інтерфейс віддає сам сервіс (app/faceinsight/static) - користувачеві Node не потрібен.
// Під час розробки (npm run dev) запити до API йдуть на запущений сервіс.
const service = 'http://127.0.0.1:8750'

export default defineConfig({
  plugins: [react()],
  base: '/',
  build: {
    outDir: '../app/faceinsight/static',
    emptyOutDir: true,
    chunkSizeWarningLimit: 900,
  },
  server: {
    port: 5173,
    proxy: {
      '/api': service,
      '/scene': service,
      '/viewer': service,
      '/static': service,
      '/media': service,
      '/ws': { target: service.replace('http', 'ws'), ws: true },
    },
  },
})
