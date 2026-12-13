# Brush (ViewerStudio fork) — notes for Claude Code

Fork of github.com/ArthurBrussee/brush (Apache-2.0). Branch `viewerstudio` = what ViewerStudio ships
(GitHub Pages build → https://thomaspurviance123-a11y.github.io/brush/, raw wasm-pack output under `/pkg/`).

## Rules (owner)
- Reply in German; commit titles short; the owner reviews. Small focused commits.
- Commits as `KcUp <238320638+thomaspurviance123-a11y@users.noreply.github.com>`.
- Pull requests to ArthurBrussee/brush only after the owner's OK per PR, no AI mention in PR text.
  Open upstream PR: #580 (run wasm constructors once, branch `fix/wasm-call-ctors-once`).
- Test on the owner's RTX 3070 in Chrome before handing over; compare quality with Postshot on his scans.

## Build
- Rust 1.100+ (see rust-toolchain / CI), `rustup target add wasm32-unknown-unknown`, `npm install -g wasm-pack`.
- Web: `npm ci`, then in `apps/brush-app/web`: `npm run build:wasm-release` and `npx vite build`
  (dev: `npm run dev`). Native: `cargo run --release` (fast tests on the GPU).

## ViewerStudio embedding (apps/brush-app/src/wasm.rs, EmbeddedApp)
- `train(url, configJson)` (TrainStreamConfig fields, kebab-case, merged onto defaults), `status()` JSON,
  `take_log()`, `set_paused`, `reset`, `destroy`, `export_ply()`, `set_controls(preset, invertZoom, emulateMiddle)`.
- Camera controls follow ViewerStudio's viewport presets (camera_controls.rs `drag_action`).
- View mode and controls survive new processes (ui_process.rs). blob:/data: dataset URLs are accepted.
- After changing the web build, ViewerStudio's vendored copy must be updated (see ViewerStudio CLAUDE.md).

## Next work (agreed): training quality vs Postshot
- Done: camera pose refinement (`lr-pose`, 0.1 = on; score with `--eval-align-steps 100`, plain eval scores are
  misleading once training cameras move).
- Haze (half-transparent splats in front of a camera) in scenes with few photos, per-photo exposure compensation, longer splat growth / better growth
  defaults (ViewerStudio currently sends growth-stop-iter = 55 % of steps, select fraction 0.4, threshold 0.0018).
