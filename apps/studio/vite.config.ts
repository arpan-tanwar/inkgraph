import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

/**
 * The `@inkgraph/*` workspace packages resolve through their `exports` maps
 * to `dist/` (built by the `build:deps` pre-script). GLSL kernels are read
 * straight out of `packages/shader-lib/shaders/` with `?raw` imports, so the
 * studio bundles the one canonical copy of every kernel (invariant 3).
 */
export default defineConfig({
  plugins: [react()],
  build: {
    target: "es2022",
    outDir: "dist",
    emptyOutDir: true,
    sourcemap: true,
    assetsInlineLimit: 0,
  },
  server: {
    port: 5173,
    strictPort: false,
  },
});
