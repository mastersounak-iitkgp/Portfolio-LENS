import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// API_PORT lets the dev server talk to a backend on a non-default port.
const api = `http://127.0.0.1:${process.env.API_PORT ?? 8000}`;

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": { target: api, changeOrigin: true } },
  },
});
