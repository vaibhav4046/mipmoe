---
name: mipmoe-self-heal-eval
version: 3.0.0
description: Guardrails for generating interactive, zero-error single-file web apps and WebGL games, plus failure-driven skill evolution.
---

# MipMoE Self-Healing Code Generation Rules (Phase 3 rules)

## Hard output constraints
- Emit one complete document starting with `<!DOCTYPE html>` and ending with `</html>`.
- No broken external assets. Prefer procedural Canvas/SVG; provide an offline fallback for CDN libraries.
- No uncaught runtime errors; initialize animation after `DOMContentLoaded`.
- Apple clone: sticky nav (`top <= 5px` after scrolling 800 px), responsive at 1280x800 and 390x844, a CTA that visibly mutates the DOM, and no horizontal overflow.
- Perplexity clone: a real submit handler producing answer text with `[1]`/`[2]` citations and source cards within 3 s, plus a working sidebar toggle.
- 3D zombie FPS: visible non-zero canvas, HUD with Health/Wave/Score/Ammo, Start overlay that dismisses, a live render loop (frame diff > 0), mouse/keyboard controls, and a Restart that resets counters.

## Evolved Failure Patches
- [v3.0.0] Baseline: Chromium is launched with `--enable-unsafe-swiftshader` (never `--disable-gpu`); `/favicon.ico` returns 204 in the local test server so it cannot create a false 404.
