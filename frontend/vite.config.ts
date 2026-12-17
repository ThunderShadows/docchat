import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// https://vite.dev/config/ and https://vitest.dev/config/
export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'node', // the parser and client tests need no DOM
    include: ['src/**/*.test.ts'],
  },
})
