// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
import { copyFileSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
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
        const files: string[] = [];
        const copy = (rel: string) => {
          for (const e of readdirSync(join(src, rel), { withFileTypes: true })) {
            const r = rel ? `${rel}/${e.name}` : e.name;
            if (e.isDirectory()) copy(r);
            else if (/\.(js|wasm|ts)$/.test(e.name)) {
              mkdirSync(join(out, rel), { recursive: true });
              copyFileSync(join(src, r), join(out, r));
              files.push(r);
            }
          }
        };
        copy('');
        writeFileSync(join(out, 'files.json'), JSON.stringify(files));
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
