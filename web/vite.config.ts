import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In dev, the API runs on :8000 (or NEUROROUTE_API); the proxy keeps the browser on one origin.
const api = process.env.NEUROROUTE_API ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/v1": api,
      "/health": api,
    },
  },
});
