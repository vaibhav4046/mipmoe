# doom-browser-pool report

Scope: `mipmoe/browser/`, `mipmoe/pool/`, `tests/test_browser_*.py`, `tests/test_pool_*.py`. No GPU, no model load, no downloads.

## mipmoe/browser
- `BrowserTool` (navigate, read, snapshot, find, click, type_text, screenshot, tabs, download) over a `BrowserDriver` interface.
  Drivers: `FakeDriver` (tests) and `PlaywrightDriver` (headless Chromium, used only when `playwright` is importable; nothing is installed).
- Safety (`safety.py`): loopback-only origin allowlist (`allow_origin` / `--allow-origin` / `MIPMOE_BROWSER_ALLOW`), only http(s),
  `file://`, `chrome://`, `about:` (except blank), `javascript:`, `data:` blocked, `user:pass@` and credential-like query keys blocked,
  redirects to a disallowed origin refused and the tab blanked, Playwright requests to disallowed origins aborted.
- Page text is data: wrapped in a per-call-nonce fence, `untrusted: True`, `data_tag: untrusted_web_content`, instruction-like phrases flagged in `injection_suspected`.
- Human-only: typing into password/payment fields and pressing pay/place-order controls or submitting a payment form are refused.
  Downloads are off by default and need both `downloads_enabled` and `approved=True` (approval_required).
- Every call: `governance.enforce` (action read/draft/browser_download) then a provenance record (also in pass-through mode). Typed text is never logged or hashed.
- MCP stdio: `python -m mipmoe.browser.mcp`; mountable via `tool_specs()` / `call_tool(tool, name, args)`.

## mipmoe/pool
- `catalog.py`: tiers from `active_params_b` only (light <= 4B, mid <= 8B, heavy above; None = unclassified).
  `tok_s` is a number only when the registry says `measured: true` with a number; else None, excluded from speed ranking.
  Fit from stated GiB sizes and the registry `fit_rule` for profiles cpu-8gb, gpu-4gb, gpu-6gb, gpu-8-12gb (gated at 8 GiB). Reports are labelled ESTIMATE unless the registry cites a benchmark artifact.
- `router.py`: complexity from `workflows.neuro_router.route_task` (fast->light, deep->mid, swarm/chief_of_staff->heavy, never off-device);
  `run_with_escalation` goes up a tier on verifier failure (`verify_json`, `verify_exit_code`, or any callable) and stops at heavy; `TierController` de-escalates after N consecutive passes.
- Estimates: latency only from a measured tok/s, compute as 2 x active params x tokens; labelled ESTIMATE.
- Every report carries the disclaimer: no claim that any local model replaces a frontier cloud model.
- Abliterated builds are excluded unless `--include-uncensored`, and are never auto-picked.

## Limits
- Pool tiers are by active parameters, not quality; no eval compares tiers or any frontier model. The only measured speed in the registry is qwen4-35b-a3b at 1M context (1.598 tok/s), so the latency estimate for that model is pessimistic for short prompts.
- `cpu-8gb` has no benchmark and every registry model is ssd-paged there.
- Accessibility-snapshot is a DOM-derived element list, not the browser's full AX tree.
- Playwright driver has one browser context, 400-element cap per snapshot, no iframe/shadow-DOM traversal.
