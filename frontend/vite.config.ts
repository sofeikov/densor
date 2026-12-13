import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "/static/",
  build: {
    outDir: "../densor/dashboard/static",
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:7700",
        changeOrigin: true,
      },
      "/docs": {
        target: "http://127.0.0.1:7700",
        changeOrigin: true,
      },
      "/openapi.json": {
        target: "http://127.0.0.1:7700",
        changeOrigin: true,
      },
    },
  },
});
