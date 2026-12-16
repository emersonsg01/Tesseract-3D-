import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Em desenvolvimento, a API roda com: tesseract3d serve (porta 8765)
const backend = "http://127.0.0.1:8765";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": backend,
      "/files": backend,
      "/mcp": backend,
      "/docs": backend,
      "/openapi.json": backend,
    },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 2500 },
});
