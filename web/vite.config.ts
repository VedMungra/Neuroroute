import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

// In dev, the API runs on :8000 (or NEUROROUTE_API); the proxy keeps the browser on one origin.
export default defineConfig(({ mode }) => {
  const api = loadEnv(mode, ".", "").NEUROROUTE_API || "http://localhost:8000";
  return {
    plugins: [react(), tailwindcss()],
    server: {
      proxy: {
        "/v1": api,
        "/health": api,
      },
    },
  };
});
