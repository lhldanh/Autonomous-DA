import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The console is served by the FastAPI app at `/` (dataworker/api/static.py) from `web/dist`.
// No inline scripts or styles are emitted: the app's CSP is `script-src 'self'`.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "dist",
    sourcemap: false,
    assetsInlineLimit: 0,
    cssCodeSplit: false,
    modulePreload: { polyfill: false },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    restoreMocks: true,
  },
});
