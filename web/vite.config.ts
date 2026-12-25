import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [svelte()],
  // The built pages are committed, so that running the station needs Python only.
  build: { outDir: "../inspection/pages", emptyOutDir: true, assetsInlineLimit: 0 },
  server: { host: "127.0.0.1", port: 8281, proxy: { "/api": { target: "http://127.0.0.1:8280", changeOrigin: true } } },
});
