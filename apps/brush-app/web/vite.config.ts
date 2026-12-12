import { copyFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import wasm from 'vite-plugin-wasm';
import topLevelAwait from 'vite-plugin-top-level-await';

// `BRUSH_BASE_PATH` lets us deploy under a sub-path (e.g. `/brush-demo` on
// GitHub Pages) without hard-coding it.
const base = process.env.BRUSH_BASE_PATH || '/';

export default defineConfig({
  base,
  plugins: [
    react(),
    wasm(),
    topLevelAwait(),
    {
      // The raw wasm-pack output under pkg/, for apps that embed Brush (ViewerStudio).
      name: 'copy-wasm-pkg',
      apply: 'build',
      closeBundle() {
        const src = join(import.meta.dirname, 'pkg'), out = join(import.meta.dirname, 'dist', 'pkg');
        mkdirSync(out, { recursive: true });
        for (const f of readdirSync(src)) {
          if (/\.(js|wasm|d\.ts)$/.test(f)) copyFileSync(join(src, f), join(out, f));
        }
      },
    },
  ],
  build: { target: 'es2022' },
  server: {
    port: 5173,
    strictPort: true,
    fs: {
      // Allow Vite to read the generated `pkg/` next to this config.
      allow: ['..'],
    },
  },
});
