"""Objective, deterministic anti-slop design taste gate.

Playwright measures the rendered DOM; ``score_from_metrics`` converts those
measurements into a 0-100 score with hard pass/fail checks. No subjective
"looks nice" judgment is used. Qwen4's vision tower may inspect the screenshots
separately; this gate is the deterministic, reproducible half.

Checks (each worth points):
  - zero pageerror / console.error        (20)
  - semantic structure present            (15)
  - readable body typography (>=12px)    (15)
  - no horizontal overflow               (15)
  - contrast ratio >= 4.5:1              (15)
  - interactive elements have bbox > 0   (10)
  - desktop + mobile screenshots exist    (10)

Passing requires score >= PASS_SCORE (75) AND every hard check true.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

PASS_SCORE = 75

_METRICS_JS = """() => {
  const root = document.documentElement;
  const body = document.body || {};
  const cs = getComputedStyle(body);
  const size = parseFloat(cs.fontSize) || 0;
  const color = cs.color || 'rgb(0,0,0)';
  const bg = cs.backgroundColor || 'rgba(0,0,0,0)';
  const parse = s => (s.match(/[\\d.]+/g) || ['0','0','0']).slice(0,3).map(Number);
  const lum = rgb => {
    const c = rgb.map(v => { v /= 255; return v <= 0.03928 ? v/12.92 : Math.pow((v+0.055)/1.055, 2.4); });
    return 0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2];
  };
  const l1 = lum(parse(color)), l2 = lum(parse(bg));
  const contrast = (Math.max(l1,l2)+0.05)/(Math.min(l1,l2)+0.05);
  const allInteractive = [...document.querySelectorAll('button, a, input, [role=button]')];
  // Hidden elements (e.g. a closed modal's button) have no box by design and
  // must not be counted as a layout defect.
  const interactive = allInteractive.filter(e => {
    const s = getComputedStyle(e);
    return s.display !== 'none' && s.visibility !== 'hidden' && e.getClientRects().length > 0;
  });
  const zeroBoxes = interactive.filter(e => { const r = e.getBoundingClientRect(); return r.width < 1 || r.height < 1; }).length;
  return {
    scrollWidth: root.scrollWidth,
    clientWidth: root.clientWidth,
    bodyFontPx: size,
    contrast: Math.round(contrast * 100) / 100,
    semanticTags: document.querySelectorAll('header, nav, main, section, footer, h1, h2').length,
    interactiveCount: interactive.length,
    zeroSizeInteractive: zeroBoxes
  };
}"""


def collect_metrics(page: Any) -> dict[str, Any]:
    metrics = page.evaluate(_METRICS_JS)
    errors = getattr(page, "_mipmoe_errors", None)
    if errors is None:
        errors = []
    return {
        "page_errors": len([e for e in errors if str(e).startswith("PageError")]),
        "console_errors": len([e for e in errors if str(e).startswith("ConsoleError")]),
        **metrics,
    }


def score_from_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Pure scoring function - unit-testable without a browser."""
    checks: dict[str, bool] = {
        "zero_pageerror": int(metrics.get("page_errors", 0)) == 0,
        "zero_console_error": int(metrics.get("console_errors", 0)) == 0,
        "semantic_structure": int(metrics.get("semanticTags", 0)) >= 3,
        "readable_typography": float(metrics.get("bodyFontPx", 0)) >= 12,
        "no_horizontal_overflow": int(metrics.get("scrollWidth", 0)) <= int(metrics.get("clientWidth", 0)) + 2,
        "contrast": float(metrics.get("contrast", 0)) >= 4.5,
        "interactive_boxes": int(metrics.get("interactiveCount", 0)) > 0
        and int(metrics.get("zeroSizeInteractive", 0)) == 0,
        "screenshots": bool(metrics.get("screenshots", False)),
    }
    weights = {
        "zero_pageerror": 12, "zero_console_error": 8, "semantic_structure": 15,
        "readable_typography": 15, "no_horizontal_overflow": 15, "contrast": 15,
        "interactive_boxes": 10, "screenshots": 10,
    }
    score = sum(weights[k] for k, ok in checks.items() if ok)
    return {"score": score, "passed": score >= PASS_SCORE and all(checks.values()), "checks": checks}


def audit(target: str, out_dir: str | Path, is_file: bool = True) -> dict[str, Any]:
    """Render a local HTML file or URL in headless Chromium and score it."""
    from playwright.sync_api import sync_playwright

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    desktop = out / "desktop.png"
    mobile = out / "mobile.png"
    errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda e: errors.append(f"PageError: {e}"))
        page.on("console", lambda m: errors.append(f"ConsoleError: {m.text}") if m.type == "error" else None)
        page._mipmoe_errors = errors
        url = target if not is_file else Path(target).resolve().as_uri()
        page.goto(url, wait_until="domcontentloaded", timeout=20000)
        page.wait_for_timeout(400)
        page.screenshot(path=str(desktop))
        mobile_metrics = None
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        page.screenshot(path=str(mobile))
        metrics = collect_metrics(page)
        browser.close()

    metrics["screenshots"] = desktop.exists() and mobile.exists()
    result = score_from_metrics(metrics)
    result.update({
        "target": target,
        "metrics": metrics,
        "errors": errors,
        "screenshots": {"desktop": str(desktop), "mobile": str(mobile)},
    })
    return result


__all__ = ["audit", "score_from_metrics", "collect_metrics", "PASS_SCORE"]
