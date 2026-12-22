"""Interactive self-healing Playwright evaluation loop.

Prompts the OpenAI-compatible gateway for three single-file apps, serves them
locally, and verifies real behavior in headless Chromium with
``--enable-unsafe-swiftshader`` (never ``--disable-gpu``). Failed assertions are
fed back to the model for up to MAX_RETRIES attempts.

The report explicitly records ``backend_mode`` so mock-fixture runs are never
mistaken for live model speed.
"""
from __future__ import annotations

import http.server
import json
import os
import re
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import httpx
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # this file also runs as a standalone script
API_URL = os.environ.get("MIPMOE_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL_ID = os.environ.get("MIPMOE_ACTIVE_MODEL", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS")
MAX_RETRIES = int(os.environ.get("MIPMOE_EVAL_RETRIES", "4"))
OUT_DIR = ROOT / "eval_outputs"
SKILL_PATH = ROOT / "skills" / "mipmoe-self-heal-eval" / "SKILL.md"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASKS = [
    {
        "name": "apple_clone",
        "prompt": (
            "Build a polished single-file HTML/CSS/JS clone of the Apple homepage. "
            "Sticky translucent nav, full-bleed hero with Buy and Learn More CTA buttons "
            "that open a visible preview, responsive 2-column Bento grid, multi-column footer. "
            "No horizontal overflow at 390px. Output ONLY valid HTML starting with <!DOCTYPE html>."
        ),
    },
    {
        "name": "perplexity_clone",
        "prompt": (
            "Build a single-file HTML/CSS/JS clone of Perplexity AI in dark mode. "
            "Collapsible left sidebar and a search composer with a real submit handler: "
            "typing a question and submitting must render answer text with inline [1] and [2] "
            "citation badges plus two source cards within 3 seconds. "
            "Output ONLY valid HTML starting with <!DOCTYPE html>."
        ),
    },
    {
        "name": "cod_zombie_3d",
        "prompt": (
            "Build a playable single-file 3D First-Person Zombie Shooter using Three.js with a "
            "Canvas 2D fallback. Visible canvas, HUD with Health/Wave/Score/Ammo, Start overlay "
            "that dismisses, live animation loop, WASD + mouse-click shooting, and a Restart "
            "button that resets Wave and Health. Output ONLY valid HTML starting with <!DOCTYPE html>."
        ),
    },
]


def load_reskill_system_prompt() -> str:
    if SKILL_PATH.exists():
        return (
            "You are a principal frontend and WebGL systems engineer. "
            "Follow these active ReSkill rules strictly:\n\n"
            + SKILL_PATH.read_text(encoding="utf-8")
        )
    return "You are a principal frontend engineer. Output only valid, zero-error single-file HTML."


def extract_html(text: str) -> str:
    fenced = re.search(r"```(?:html)?\s*(<!DOCTYPE html>[\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    start = text.lower().find("<!doctype html>")
    if start == -1:
        return text.strip()
    end = text.lower().find("</html>", start)
    return text[start : end + len("</html>")].strip() if end != -1 else text[start:].strip()


def call_llm(messages: list[dict]) -> tuple[str, dict]:
    response = httpx.post(
        API_URL,
        json={
            "model": MODEL_ID,
            "messages": messages,
            "temperature": 0.7,
            "top_p": 0.9,
            "presence_penalty": 1.2,
        },
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"], data.get("usage", {})


def serve_dir(directory: Path, port: int) -> socketserver.TCPServer:
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def do_GET(self):
            if self.path.split("?")[0] == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            super().do_GET()

        def log_message(self, fmt, *args):
            pass

    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", port), QuietHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _attach_listeners(page, errors: list[str]) -> None:
    page.on("pageerror", lambda err: errors.append(f"PageError: {err}"))
    page.on(
        "console",
        lambda msg: errors.append(f"ConsoleError: {msg.text}")
        if msg.type == "error"
        else None,
    )
    page.on("requestfailed", lambda req: errors.append(f"RequestFailed: {req.url}"))
    page.on(
        "response",
        lambda response: errors.append(f"HTTP {response.status}: {response.url}")
        if response.status >= 400
        else None,
    )


def verify_task(task: dict, url: str, screenshot: Path) -> tuple[bool, list[str], list[str]]:
    """Run every interactive assertion. Returns (ok, errors, check_details)."""
    name = task["name"]
    errors: list[str] = []
    checks: list[str] = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        checks.append(f"{label}: {'PASS' if condition else 'FAIL'}{(' — ' + detail) if detail else ''}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        _attach_listeners(page, errors)
        page.goto(url, wait_until="domcontentloaded", timeout=20000)
        page.wait_for_timeout(700)

        if name == "apple_clone":
            sticky_top = page.evaluate(
                """() => { window.scrollTo(0, 800); const el = document.querySelector('nav, header');
                       return el ? el.getBoundingClientRect().top : null; }"""
            )
            check("sticky_nav_top<=5", sticky_top is not None and sticky_top <= 5, f"top={sticky_top}")
            page.wait_for_timeout(200)
            desktop_overflow = page.evaluate(
                "() => document.documentElement.scrollWidth <= window.innerWidth"
            )
            check("no_overflow_1280x800", bool(desktop_overflow))

            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(300)
            mobile_overflow = page.evaluate(
                "() => document.documentElement.scrollWidth <= window.innerWidth"
            )
            check("no_overflow_390x844", bool(mobile_overflow))

            page.set_viewport_size({"width": 1280, "height": 800})
            page.wait_for_timeout(200)
            cta_mutated = page.evaluate(
                """() => {
                     const buttons = [...document.querySelectorAll('.cta, button, a[href^="#"]')];
                     if (!buttons.length) return false;
                     const before = document.body.innerHTML.length;
                     buttons[0].click();
                     const modal = document.getElementById('modal');
                     if (modal && !modal.hidden) return true;
                     return document.body.innerHTML.length !== before || window.scrollY > 0;
                   }"""
            )
            check("cta_mutates_dom", bool(cta_mutated))

            images_ok = page.evaluate(
                "() => [...document.images].every(i => i.complete && i.naturalWidth > 0)"
            )
            check("images_not_broken", bool(images_ok))

        elif name == "perplexity_clone":
            try:
                page.locator("input, textarea").first.fill("Explain MoE caching", timeout=5000)
                submit = page.locator(
                    "#go, .composer button, form button, button[type=submit]"
                ).first
                if submit.count() == 0:
                    submit = page.locator("button").last
                submit.click(timeout=5000)
            except Exception as exc:
                errors.append(f"SubmitInteractionFailed: {exc}")
            try:
                page.wait_for_function(
                    "() => document.body.innerText.includes('[1]')", timeout=3000
                )
            except Exception as exc:
                errors.append(f"AnswerTimeout: {exc}")

            answer = page.evaluate(
                "() => { const el = document.getElementById('answer'); return (el ? el.innerText : document.body.innerText) || ''; }"
            )
            check("answer_text_present", "Explain MoE caching" in answer or len(answer) > 60)
            check("citation_1", "[1]" in answer)
            check("citation_2", "[2]" in answer)
            source_cards = page.evaluate("() => document.querySelectorAll('.card, .source').length")
            check("source_cards>=2", int(source_cards) >= 2, f"cards={source_cards}")

            left_before = page.evaluate(
                "() => { const e = document.querySelector('aside, #side'); return e ? e.getBoundingClientRect().left : null; }"
            )
            page.evaluate(
                "() => { const b = document.getElementById('toggle') || document.querySelector('aside button, header button'); if (b) b.click(); }"
            )
            page.wait_for_timeout(400)
            left_after = page.evaluate(
                "() => { const e = document.querySelector('aside, #side'); return e ? e.getBoundingClientRect().left : null; }"
            )
            check(
                "sidebar_toggle_changes_geometry",
                left_before is not None
                and left_after is not None
                and abs(left_after - left_before) > 10,
                f"{left_before} -> {left_after}",
            )

        elif name == "cod_zombie_3d":
            canvas = page.locator("canvas").first
            canvas_count = page.locator("canvas").count()
            canvas_size = page.evaluate(
                "() => { const c = document.querySelector('canvas'); return c ? [c.width, c.height] : [0,0]; }"
            )
            check(
                "canvas_visible",
                canvas_count > 0 and canvas_size[0] > 0 and canvas_size[1] > 0,
                f"count={canvas_count} size={canvas_size}",
            )
            body_text = page.evaluate("() => document.body.innerText.toLowerCase()")
            hud_ok = all(word in body_text for word in ("health", "wave", "score", "ammo"))
            check("hud_fields", hud_ok)

            page.evaluate("() => { const b = document.getElementById('start'); if (b) b.click(); }")
            page.wait_for_timeout(400)
            overlay_hidden = page.evaluate(
                """() => { const e = document.getElementById('overlay');
                       return !e || getComputedStyle(e).display === 'none' || e.offsetParent === null; }"""
            )
            check("start_dismisses_overlay", bool(overlay_hidden))

            box = canvas.bounding_box()
            if box:
                frame_a = page.screenshot(clip=box)
                page.wait_for_timeout(500)
                frame_b = page.screenshot(clip=box)
                check("live_frame_diff", frame_a != frame_b, f"{len(frame_a)} vs {len(frame_b)} bytes")
            else:
                check("live_frame_diff", False, "no canvas bounding box")

            ammo_before = page.evaluate(
                "() => { const e = document.getElementById('ammo'); return e ? parseInt(e.textContent,10) : -1; }"
            )
            page.keyboard.down("w")
            page.wait_for_timeout(250)
            if box:
                page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.wait_for_timeout(250)
            page.keyboard.up("w")
            ammo_after = page.evaluate(
                "() => { const e = document.getElementById('ammo'); return e ? parseInt(e.textContent,10) : -1; }"
            )
            check(
                "input_updates_hud",
                ammo_before > 0 and (ammo_after < ammo_before or ammo_after == 0),
                f"ammo {ammo_before} -> {ammo_after}",
            )

            page.evaluate("() => { const b = document.getElementById('restart'); if (b) b.click(); }")
            page.wait_for_timeout(300)
            wave = page.evaluate(
                "() => { const e = document.getElementById('wave'); return e ? parseInt(e.textContent,10) : -1; }"
            )
            health = page.evaluate(
                "() => { const e = document.getElementById('health'); return e ? parseInt(e.textContent,10) : -1; }"
            )
            check("restart_resets_state", wave == 1 and health == 100, f"wave={wave} health={health}")

        page.set_viewport_size({"width": 1280, "height": 800})
        page.wait_for_timeout(150)
        page.screenshot(path=str(screenshot), full_page=False)
        browser.close()

    failed = [c for c in checks if ": FAIL" in c]
    ok = not errors and not failed and bool(checks)
    return ok, errors, checks


LlmFn = Callable[[list[dict]], tuple[str, dict]]
VerifyFn = Callable[[dict, str, Path], tuple[bool, list[str], list[str]]]


def run_single_task(
    task: dict,
    out_dir: Path,
    port: int,
    llm_fn: LlmFn = call_llm,
    verify_fn: VerifyFn = verify_task,
    max_retries: int | None = None,
    system_prompt: str | None = None,
) -> dict:
    """Generate -> verify -> feed failures back. Injectable for unit tests."""
    retries = max_retries or MAX_RETRIES
    messages = [
        {"role": "system", "content": system_prompt or load_reskill_system_prompt()},
        {"role": "user", "content": task["prompt"]},
    ]
    out_file = out_dir / f"{task['name']}.html"
    shot_file = out_dir / f"{task['name']}.png"
    url = f"http://127.0.0.1:{port}/{task['name']}.html"

    passed, errors, checks, attempts, tok_s = False, [], [], 0, 0.0
    for attempt in range(1, retries + 1):
        attempts = attempt
        started = time.perf_counter()
        raw, usage = llm_fn(messages)
        elapsed = max(0.01, time.perf_counter() - started)
        completion = int(usage.get("completion_tokens", 0))
        tok_s = round(completion / elapsed, 2) if completion else 0.0

        out_file.write_text(extract_html(raw), encoding="utf-8")
        ok, errors, checks = verify_fn(task, url, shot_file)
        if ok:
            passed = True
            print(f"[PASS] {task['name']} on attempt {attempt} ({elapsed:.1f}s, {tok_s} tok/s)")
            break

        print(f"[RETRY {attempt}/{retries}] {task['name']} | errors={errors} | failed={[c for c in checks if ': FAIL' in c]}")
        messages.append({"role": "assistant", "content": raw})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Automated Chromium verification failed.\n"
                    f"Console/page errors: {errors}\n"
                    f"Failed assertions: {[c for c in checks if ': FAIL' in c]}\n"
                    "Fix every failure and return the complete corrected HTML "
                    "starting with <!DOCTYPE html>."
                ),
            }
        )

    return {
        "task": task["name"],
        "passed": passed,
        "attempts": attempts,
        "last_tok_s": tok_s,
        "last_errors": errors,
        "checks": checks,
        "output_html": str(out_file),
        "screenshot": str(shot_file),
    }


def detect_backend_mode() -> str:
    base = API_URL.rsplit("/v1/", 1)[0] if "/v1/" in API_URL else ""
    try:
        response = httpx.get(f"{base}/health", timeout=3)
        if response.status_code == 200:
            return str(response.json().get("backend_mode", "live_inference"))
    except Exception:
        pass
    return "unreachable"


def run_suite() -> dict:
    port = int(os.environ.get("MIPMOE_EVAL_SERVE_PORT", "9105"))
    httpd = serve_dir(OUT_DIR, port)
    backend_mode = detect_backend_mode()
    report: dict = {
        "model": MODEL_ID,
        "api_url": API_URL,
        "backend_mode": backend_mode,
        "timestamp": time.time(),
        "results": [],
    }
    try:
        for task in TASKS:
            print(f"\n=== Self-Healing Benchmark: {task['name']} ===")
            report["results"].append(run_single_task(task, OUT_DIR, port))

        # Objective design taste gate: measure the final rendered DOM of every
        # generated app. Recorded as evidence; does not alter pass/fail above.
        try:
            from autonomy.design_taste_gate import audit as taste_audit

            for result in report["results"]:
                html_path = result.get("output_html")
                if html_path and Path(html_path).exists():
                    taste = taste_audit(
                        html_path, str(OUT_DIR / f"{result['task']}_taste")
                    )
                    result["design_taste"] = {
                        "score": taste["score"],
                        "passed": taste["passed"],
                        "checks": taste["checks"],
                    }
                    print(f"[DesignTaste] {result['task']}: "
                          f"{taste['score']}/100 passed={taste['passed']}")
        except Exception as exc:  # pragma: no cover - browser availability
            report["design_taste_error"] = str(exc)
    finally:
        httpd.shutdown()

    report_path = OUT_DIR / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to {report_path}")
    return report


if __name__ == "__main__":
    result = run_suite()
    passed = sum(1 for r in result["results"] if r["passed"])
    print(f"\nFinal: {passed}/{len(result['results'])} tasks passed "
          f"(backend_mode={result['backend_mode']}).")
