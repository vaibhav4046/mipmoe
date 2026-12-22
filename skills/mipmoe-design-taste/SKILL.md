---
name: mipmoe-design-taste
version: 1.0.0
description: Objective anti-slop design rules enforced by Playwright DOM measurements and rendered screenshots, not subjective taste.
---

# MipMoE Objective Design Taste Gate

These rules are enforced deterministically by `autonomy/design_taste_gate.py`.
A page passes only when score >= 75 AND every hard check is true.

## Hard checks
- Zero `pageerror` and zero `console.error`. Never ship a page that logs errors.
- Semantic structure: at least 3 of `header, nav, main, section, footer, h1, h2`.
- Readable typography: computed body `font-size >= 12px`.
- No horizontal overflow: `scrollWidth <= clientWidth + 2` at 1280x800 and 390x844.
- Contrast: computed body text/background contrast ratio >= 4.5:1.
- Every interactive element (`button, a, input, [role=button]`) has a non-zero
  bounding box at both viewports.
- Desktop (1280x800) and mobile (390x844) screenshots are captured.

## Anti-slop rules
- No default Bootstrap/Tailwind "card grid with purple gradient" look. Choose a
  deliberate palette and type scale; vary rhythm between sections.
- Real spacing rhythm: use a consistent 8px-based scale, not arbitrary margins.
- Motion has a purpose (state transition, focus, progress), never decoration.
- Prefer procedural SVG/Canvas over broken external image assets.
- Mobile is a first-class layout, not a scaled-down desktop.

## Workflow
1. Render the page in headless Chromium with `--enable-unsafe-swiftshader`.
2. Collect DOM metrics; run `score_from_metrics`.
3. Save screenshots; let Qwen4's vision tower inspect them separately.
4. If a hard check fails, feed the exact failing check text back to the model.
